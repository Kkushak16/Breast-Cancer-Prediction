"""Write kaggle/rank_average.ipynb. Run: python kaggle/build_notebook.py"""
import json
from pathlib import Path

CELLS = [("markdown", """# Day 99 progression risk: ridge Cox + TabPFN v2, rank average

Two models trained on the 1,146 registry patients, averaged by rank inside each `STUDYTYPE`.

- **Ridge Cox** on 30 clinical features.
- **TabPFN v2** on the same features. Its target is the martingale residual of a model without features, which is high for patients who progressed earlier than expected.

Registry cross-validation, 5 folds x 3 splits: Cox 0.642, TabPFN 0.646, average 0.648. There are no trial labels, so these numbers say nothing direct about the trial half of the score.

Masked columns are used as numbered codes only. Runs offline on CPU. Built with PriorLabs-TabPFN."""),
("code", """import glob, os, subprocess, sys
os.environ.update(TABPFN_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1")

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert hits, f"attach the input that holds {name}"
    return hits[0]

# --no-deps: everything else TabPFN needs is already in the Kaggle image.
wheels = glob.glob(os.path.join(os.path.dirname(find("tabpfn-2.2.1-*.whl")), "*.whl"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *wheels], check=True)"""),
("code", """from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor

D = Path(find("sample_submission.csv")).parent
WEIGHTS = find("tabpfn-v2-regressor.ckpt")"""),
("markdown", "## Features\n\nVisit counts and missing flags are left out on purpose, because they describe how a study records data. Whether a patient had prior treatment is kept."),
("code", """def features(split):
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
    return x.astype(float).replace([np.inf, -np.inf], np.nan), t"""),
("markdown", "## Models"),
("code", """def ridge_cox(x, time, event, alpha=100.0):
    \"\"\"Newton fit of a Cox model with Breslow ties and penalty alpha/2 * |b|^2.\"\"\"
    order = np.argsort(-time, kind="stable")
    x, time, event = x[order], time[order], event[order]
    last = np.searchsorted(-time, -time, side="right") - 1  # end of each row's risk set
    b = np.zeros(x.shape[1])
    for _ in range(50):
        r = np.exp(x @ b)
        s0, s1 = np.cumsum(r), np.cumsum(r[:, None] * x, axis=0)
        s2 = np.cumsum(r[:, None, None] * x[:, :, None] * x[:, None, :], axis=0)
        i = last[event == 1]
        mean = s1[i] / s0[i, None]
        grad = (x[event == 1] - mean).sum(0) - alpha * b
        hess = (s2[i] / s0[i, None, None]).sum(0) - mean.T @ mean + alpha * np.eye(len(b))
        step = np.linalg.solve(hess, grad)
        b += step
        if np.abs(step).max() < 1e-9:
            return b
    raise RuntimeError("Cox did not converge")

def cox_predict(xtr, time, event, xte):
    imp = SimpleImputer(strategy="median").fit(xtr)
    sc = StandardScaler().fit(imp.transform(xtr))
    f = lambda v: sc.transform(imp.transform(v))
    return f(xte) @ ridge_cox(f(xtr), time, event)

def tabpfn_predict(xtr, time, event, xte):
    days = np.unique(time)
    hazard = np.cumsum([((time == d) & (event == 1)).sum() / (time >= d).sum() for d in days])
    residual = event - hazard[np.searchsorted(days, time)]
    m = TabPFNRegressor(model_path=WEIGHTS, n_estimators=4, device="cpu", random_state=0,
                        ignore_pretraining_limits=True)  # the CPU guard starts at 1,000 rows
    return m.fit(xtr.values, residual).predict(xte.values)"""),
("markdown", "## Predict and write the file\n\nA model failure stops the notebook. A silent fallback would produce a score for a different model."),
("code", """x, t = features("train")
z, u = features("test")
time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values.astype(int)

pred = pd.DataFrame({"cox": cox_predict(x, time, event, z), "pfn": tabpfn_predict(x, time, event, z)}, index=z.index)
assert np.isfinite(pred.values).all()
risk = pred.groupby(u.STUDYTYPE).rank(pct=True).mean(axis=1)

ids = pd.read_csv(D / "sample_submission.csv").USUBJID
sub = pd.DataFrame({"USUBJID": ids, "prediction": risk.reindex(ids).values})
assert sub.USUBJID.is_unique and set(sub.USUBJID) == set(u.index) and np.isfinite(sub.prediction).all()
sub.to_csv("submission.csv", index=False)
print(len(sub), "rows written;", u.STUDYTYPE.value_counts().to_dict())""")]

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"id": f"c{i}", "cell_type": k, "metadata": {}, "source": s.splitlines(True),
                 **({"outputs": [], "execution_count": None} if k == "code" else {})} for i, (k, s) in enumerate(CELLS)]}
if __name__ == "__main__":
    Path(__file__).with_name("rank_average.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
