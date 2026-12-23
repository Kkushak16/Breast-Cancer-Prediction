"""Do richer therapy-timing features and pairwise rankers beat the submitted Cox + TabPFN average?

Run: uv run --no-project --python 3.12 --with "scikit-survival,tabpfn==2.2.1,xgboost,pyarrow" python src/rich_check.py PART
PART is a fold seed (0 to 4) or shift, on the same splits as blend_check.py; see run(). "report" prints the summary.
Ideas (not code) from public notebooks, listed in docs/external_sources.md. Masked columns stay numbered codes:
every code gets the same treatment, and none is picked, named or combined with another by guesswork.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from baseline_cox import D, features, shift_groups
from metric import cindex
from prior_cox import PRIOR, predict

OUT = Path(__file__).parents[1] / "oof"  # git-ignored: per-patient predictions
rank = lambda p: p.argsort().argsort() / len(p)


def rich(split):
    x, t = features(split)
    read = lambda n: pd.read_csv(D / split / f"{n}.csv")
    decay = lambda day, years: np.exp(day.reindex(x.index).clip(upper=0) / 365 / years).fillna(0)
    has = lambda rows: x.index.isin(rows.USUBJID).astype(float)
    x["DE_NOVO"] = (t.STAGEINIT == 8).astype(float)
    recur = t.STAGEINITDAY.where(t.STAGEINIT != 8)
    x["RECUR_DX_1Y"], x["RECUR_DX_3Y"] = decay(recur, 1), decay(recur, 3)
    for k in (1, 2):
        x[f"RIB_{k}"] = (t.AEACNRIB == k).astype(float)

    m, r, s = read("PriorMED"), read("PriorRAD"), read("PriorSUR")
    m["END"] = m.PTMEDENDDAY.fillna(m.PTMEDSTARTDAY)
    last = lambda d, c: d.groupby("USUBJID")[c].max()
    x["MED_N"] = np.log1p(m.groupby("USUBJID").size().reindex(x.index).fillna(0))
    x["MED_START_1Y"], x["MED_END_1Y"], x["MED_END_3Y"] = decay(last(m, "PTMEDSTARTDAY"), 1), decay(last(m, "END"), 1), decay(last(m, "END"), 3)
    x["MED_FIRST_3Y"] = decay(m.groupby("USUBJID").PTMEDSTARTDAY.min(), 3)
    prog = m[m.PTMEDREAS == 1]
    x["PROG_ANY"], x["PROG_END_1Y"] = has(prog), decay(last(prog, "END"), 1)
    x["PD_ANY"] = has(m[m.PTMEDBRESP == 4])
    for k in (1, 2, 3):
        x[f"SET{k}_ANY"], x[f"SET{k}_END_1Y"] = has(m[m.PTMEDSET == k]), decay(last(m[m.PTMEDSET == k], "END"), 1)
    for k in range(1, 7):
        x[f"DRUG{k}_ANY"], x[f"DRUG{k}_END_3Y"] = has(m[m.PTMEDNAM == k]), decay(last(m[m.PTMEDNAM == k], "END"), 3)
    x["RAD_END_1Y"], x["SUR_1Y"] = decay(last(r, "RADIOENDDAY"), 1), decay(last(s, "SURGERYDAY"), 1)
    x["FULV_X_MED"] = x.THERAPY1 * x.MED_END_3Y

    vs, ecg = read("VS"), read("ECG")
    vs["PP"] = vs.SYSBP - vs.DIABP
    ecg["QTCFTIME"], ecg["RRINTERV"] = ecg.QTCFTIME.clip(300, 650), ecg.RRINTERV.clip(300, 1600)
    for d, cols in ((vs, ["PP", "SYSBP", "HRTRATE", "WEIGHT"]), (ecg, ["RRINTERV", "QTCFTIME"]),
                    (read("QS1"), ["SCORE1", "SCORE2", "SCORE3"]), (read("QS2"), ["SCORE4", "SCORE5"]), (read("ECOG"), ["ECOG"])):
        for c in cols:
            x[c + "_MEAN"] = d.groupby("USUBJID")[c].mean().reindex(x.index)
    return x.astype(float).replace([np.inf, -np.inf], np.nan), t


def scale(xtr, xte):
    med, lo, hi = xtr.median(), xtr.quantile(.01), xtr.quantile(.99)
    a, b = (v.fillna(med).clip(lo, hi, axis=1) for v in (xtr, xte))
    mu, sd = a.mean(), a.std()
    keep = sd > 1e-9
    return tuple(((v - mu) / sd).loc[:, keep].values for v in (a, b))


def pairwise(xtr, time, event, xte, l2, square):
    """Logistic loss on comparable pairs, which is a smooth C-index. square > 0 adds all two-way products."""
    a, b = scale(xtr, xte)
    gram = lambda u: (lambda k: k + square * k * k)(u @ a.T / a.shape[1])
    k, ev = gram(a), np.flatnonzero(event == 1)
    ok = (time[ev, None] < time) | ((time[ev, None] == time) & (event == 0))
    n = ok.sum()

    def loss(w):
        s = k @ w
        d = s[None, :] - s[ev, None]
        g = np.where(ok, expit(d), 0) / n
        ds = g.sum(0)
        ds[ev] -= g.sum(1)
        return np.where(ok, np.logaddexp(0, d), 0).sum() / n + l2 / 2 * w @ s, k @ (ds + l2 * w)
    return gram(b) @ minimize(loss, np.zeros(len(a)), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x


def horizons(xtr, time, event, xte, days=(180, 250, 350, 450, 600, 800, 1100)):
    """Progressed by day h? One small boosted model per h, weighted for censoring."""
    import xgboost as xgb
    grid = np.unique(time)
    cens = np.cumprod([1 - ((time == d) & (event == 0)).sum() / (time >= d).sum() for d in grid])
    g = lambda q: np.r_[1, cens][np.searchsorted(grid, q)].clip(.2)  # P(still followed just before q)
    p = 0
    for h in days:
        y = (event == 1) & (time < h)
        use = y | (time >= h)
        d = xgb.DMatrix(xtr[use], label=y[use], weight=1 / g(np.minimum(time[use], h)))
        b = xgb.train({"objective": "binary:logistic", "max_depth": 3, "eta": .03, "subsample": .7, "colsample_bynode": .3,
                       "min_child_weight": 5, "lambda": 10, "seed": 0, "nthread": 2}, d, 200)
        p = p + b.predict(xgb.DMatrix(xte)) / len(days)
    return p


def splits(part, x, time, event):
    if part == "shift":
        return [(np.flatnonzero(a), np.flatnonzero(b)) for g in shift_groups(x).values() for a, b in ((~g, g), (g, ~g))]
    strata = event * 4 + pd.qcut(time, 4, labels=False)
    return list(StratifiedKFold(5, shuffle=True, random_state=int(part)).split(x, strata))


def run(part):
    """"3" fits the quick models on seed 3; "pfn3" fits TabPFN on the rich features, "old3" on the submitted ones."""
    kind, part = part.rstrip("01234").replace("shift", ""), part.removeprefix("pfn").removeprefix("old")
    x, t = rich("train")
    old = features("train")[0]
    time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values
    v = old.assign(DE_NOVO=x.DE_NOVO)
    rows = []
    for k, (tr, te) in enumerate(splits(part, x, time, event)):
        T, E, a, b = time[tr], event[tr], x.iloc[tr], x.iloc[te]
        if kind:
            from tabpfn_check import TabPFNRegressor, W, residual
            q = x if kind == "pfn" else old
            m = TabPFNRegressor(model_path=str(W), n_estimators=4, device="cpu", random_state=0, ignore_pretraining_limits=True)
            p = {"rpfn" if kind == "pfn" else "pfn": m.fit(q.iloc[tr].values, residual(E, T)).predict(q.iloc[te].values)}
        else:
            p = {"cox": predict(old.iloc[tr], T, E, old.iloc[te], prior={}),
                 "prior": predict(v.iloc[tr], T, E, v.iloc[te], prior=PRIOR), "rcox": predict(a, T, E, b, 200, {}),
                 "pair": pairwise(a, T, E, b, .015, 0), "poly": pairwise(a, T, E, b, .015, .3),
                 "poly_old": pairwise(v.iloc[tr], T, E, v.iloc[te], .015, .3), "hz": horizons(a, T, E, b)}
        rows.append(pd.DataFrame(p).assign(part=part, fold=k, time=time[te], event=event[te]))
        print(part, k, flush=True)
    pd.concat(rows).to_parquet(OUT / f"rich_{kind}{part}.parquet")


BLENDS = {**{n: [n] for n in ("cox", "prior", "pfn", "rcox", "rpfn", "pair", "poly", "poly_old", "hz")},
          "cox+pfn (submitted)": ["cox", "pfn"], "rcox+rpfn": ["rcox", "rpfn"], "poly+rpfn": ["poly", "rpfn"],
          "cox+pfn+poly": ["cox", "pfn", "poly"], "prior+pfn+poly": ["prior", "pfn", "poly"], "prior+pfn+pair": ["prior", "pfn", "pair"], "poly+hz+rpfn": ["poly", "hz", "rpfn"], "rcox+poly+hz+rpfn": ["rcox", "poly", "hz", "rpfn"],
          "prior+pfn+poly+hz": ["prior", "pfn", "poly", "hz"], "all families": ["prior", "rcox", "poly", "hz", "pfn", "rpfn"]}


def load(part):
    """Join the model families of one split set. Rows are in the same order in every file."""
    d = pd.read_parquet(OUT / f"rich_{part}.parquet")
    for f, c in ((f"rich_pfn{part}", "rpfn"), (f"blend_{part}", "pfn"), (f"rich_old{part}", "pfn")):
        if (f := OUT / f"{f}.parquet").exists():
            q = pd.read_parquet(f)
            assert (q.time.values == d.time.values).all() and (q.fold.values == d.fold.values).all()
            d[c] = q[c].values
    return d


def report():
    for title, parts in {"CV": sys.argv[2] if len(sys.argv) > 2 else "01234", "Shift": ["shift"]}.items():
        d = pd.concat(map(load, parts))
        c = pd.DataFrame({n: [cindex(g.time, g.event, sum(rank(g[m].values) for m in ms))
                              for _, g in d.groupby(["part", "fold"])] for n, ms in BLENDS.items() if set(ms) <= set(d) and not d[ms].isna().any(axis=None)})
        ref = "cox+pfn (submitted)" if "cox+pfn (submitted)" in c else "cox"
        diff = c.sub(c[ref], axis=0)
        print(f"\n{title}, {len(c)} splits, diff against {ref}\n", pd.DataFrame({"mean": c.mean(), "diff": diff.mean(), "won": (diff > 0).sum()}).round(4).to_string())


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else run(sys.argv[1])
