"""Short clinical ridge Cox: repeated CV, recording-shift proxies, leaderboard noise.

Run: uv run --no-project --python 3.12 --with scikit-survival python src/baseline_cox.py
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from metric import cindex

D = Path(__file__).parents[1] / "Datasets/novartis-breastcancer"


def features(split):
    t = pd.read_csv(D / f"{split}.csv").set_index("USUBJID")
    read = lambda n: pd.read_csv(D / split / f"{n}.csv")
    x = t[["AGEGROUP", "MENOSTAT", "STAGEINIT", "META", "LOC", "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]
          + [f"METALOC{i}" for i in range(1, 7)] + [f"RECSTATUS{i}" for i in range(1, 4)]].astype(float)
    x["HISTGRAD"] = t.HISTGRAD.replace(99, np.nan)
    x["N_SITES"] = t[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1)
    x["LOG_DX"] = np.log1p(-t.STAGEINITDAY.clip(upper=0) / 365)
    for name, col, key in [("PriorMED", "PTMEDSTARTDAY", "MED"), ("PriorSUR", "SURGERYDAY", "SUR"),
                           ("PriorRAD", "RADIOSTARTDAY", "RAD")]:
        last = read(name).groupby("USUBJID")[col].max().reindex(x.index)
        x[key + "_ANY"] = last.notna().astype(float)
        x[key + "_RECENCY"] = np.exp(last.clip(upper=0) / 365 / 3).fillna(0)
    ecog = read("ECOG").sort_values("ECOGDAY").groupby("USUBJID").ECOG
    x["ECOG_LAST"] = ecog.last().reindex(x.index)
    x["ECOG_UP"] = (ecog.last() - ecog.first()).clip(lower=0).reindex(x.index)
    wt = read("VS").dropna(subset=["WEIGHT"]).sort_values("VSTESTDAY").groupby("USUBJID").WEIGHT
    x["WT_CHANGE"] = (wt.last() / wt.first() - 1).reindex(x.index)
    return x, t


def fit_predict(xtr, ytr, xte, alpha=100.0):
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), CoxPHSurvivalAnalysis(alpha=alpha))
    return m.fit(xtr, ytr).predict(xte)


def shift_groups(x):
    """Masks for training on one kind of registry patient and scoring the other."""
    n_ecog = pd.read_csv(D / "train/ECOG.csv").groupby("USUBJID").size().reindex(x.index).fillna(0).values
    return {"many vs few ECOG records": n_ecog >= 4, "prior systemic therapy vs none": x.MED_ANY.values == 1,
            "age <60 vs 60+": x.AGEGROUP.values <= 2}


if __name__ == "__main__":
    x, t = features("train")
    time, event = t.PROGRESSDAY.values, t.PROGRESS.values
    y = np.array(list(zip(event == 1, time)), dtype=[("e", bool), ("t", float)])
    strata = event * 4 + pd.qcut(time, 4, labels=False)
    fold, oof = [], np.zeros(len(x))
    for seed in range(5):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, strata):
            p = fit_predict(x.iloc[tr], y[tr], x.iloc[te])
            fold.append(cindex(time[te], event[te], p))
            oof[te] += p.argsort().argsort() / len(te) / 5
    print(f"features {x.shape[1]}  5x5 CV C = {np.mean(fold):.4f}  fold sd = {np.std(fold):.4f}")

    # A proxy for shift, not a trial score.
    for name, g in shift_groups(x).items():
        a, b = (cindex(time[o], event[o], fit_predict(x[~o], y[~o], x[o])) for o in (g, ~g))
        print(f"{name:32s} n={g.sum()}/{(~g).sum()}  score first {a:.3f}  score second {b:.3f}")

    # Sampling noise of the score at public (35%) and private (65%) sizes. Registry rows stand in for trial rows.
    rng = np.random.default_rng(0)
    for label, n1, n2 in [("public", 121, 201), ("private", 225, 373)]:
        s = [np.mean([cindex(time[i], event[i], oof[i]) for i in (rng.choice(len(x), n1), rng.choice(len(x), n2))])
             for _ in range(1000)]
        print(f"{label} LB: sd of score = {np.std(s):.4f}, 95% range = {np.ptp(np.quantile(s, [.025, .975])):.3f}")
