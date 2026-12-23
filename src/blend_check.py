"""Does the prior Cox, or XGBoost Cox, improve the Cox + TabPFN rank average?

Run: uv run --no-project --python 3.12 --with "scikit-survival,tabpfn==2.2.1,xgboost" python src/blend_check.py PART
PART is 0, 1 or 2 (a fold seed) or shift. "report" prints the summary once all parts exist in oof/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from baseline_cox import features, shift_groups
from metric import cindex
from prior_cox import PRIOR, predict

OUT = Path(__file__).parents[1] / "oof"  # git-ignored: per-patient predictions
rank = lambda p: p.argsort().argsort() / len(p)
BLENDS = {"cox": ["cox"], "prior": ["prior"], "pfn": ["pfn"], "xgb": ["xgb"], "cox+pfn (submitted)": ["cox", "pfn"],
          "prior+pfn": ["prior", "pfn"], "prior+pfn+xgb": ["prior", "pfn", "xgb"], "cox+pfn+xgb": ["cox", "pfn", "xgb"]}


def run(part):
    import xgboost as xgb
    from tabpfn_check import TabPFNRegressor, W, residual

    x, t = features("train")
    time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values
    v = x.assign(DE_NOVO=(t.STAGEINIT == 8).astype(float))
    if part == "shift":
        splits = [(np.flatnonzero(a), np.flatnonzero(b)) for g in shift_groups(x).values() for a, b in ((~g, g), (g, ~g))]
    else:
        strata = event * 4 + pd.qcut(time, 4, labels=False)
        splits = list(StratifiedKFold(5, shuffle=True, random_state=int(part)).split(x, strata))
    rows = []
    for k, (tr, te) in enumerate(splits):
        T, E = time[tr], event[tr]
        cox_tr = predict(x.iloc[tr], T, E, x.iloc[tr], prior={})
        p = {"cox": predict(x.iloc[tr], T, E, x.iloc[te], prior={}),
             "prior": predict(v.iloc[tr], T, E, v.iloc[te], prior=PRIOR)}
        m = TabPFNRegressor(model_path=str(W), n_estimators=4, device="cpu", random_state=0, ignore_pretraining_limits=True)
        p["pfn"] = m.fit(x.iloc[tr].values, residual(E, T)).predict(x.iloc[te].values)
        d = xgb.DMatrix(x.iloc[tr], label=np.where(E == 1, T, -T), base_margin=cox_tr)  # negative label = censored
        b = xgb.train({"objective": "survival:cox", "max_depth": 2, "eta": 0.03, "subsample": 0.7, "colsample_bytree": 0.5,
                       "min_child_weight": 10, "lambda": 10, "seed": 0, "nthread": 4}, d, 100)
        p["xgb"] = b.predict(xgb.DMatrix(x.iloc[te], base_margin=p["cox"]), output_margin=True)
        rows.append(pd.DataFrame(p).assign(part=part, fold=k, time=time[te], event=event[te]))
        print(part, k, flush=True)
    pd.concat(rows).to_parquet(OUT / f"blend_{part}.parquet")


def report():
    for title, parts in {"CV, 15 folds": "012", "Shift, 6 directions": ["shift"]}.items():
        d = pd.concat(pd.read_parquet(OUT / f"blend_{p}.parquet") for p in parts)
        c = pd.DataFrame({n: [cindex(g.time, g.event, sum(rank(g[m].values) for m in ms))
                              for _, g in d.groupby(["part", "fold"])] for n, ms in BLENDS.items()})
        diff = c.sub(c["cox+pfn (submitted)"], axis=0)
        print(f"\n{title}\n", pd.DataFrame({"mean": c.mean(), "diff": diff.mean(), "won": (diff > 0).sum()}).round(4).to_string())


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else run(sys.argv[1])
