"""TabPFN variants for the registry half. Same splits and rules as registry_check.py.

Run: uv run --no-project --python 3.12 --with "scikit-survival,tabpfn==2.2.1,xgboost,pyarrow" python src/registry_tabpfn.py SEED [FOLD]
"""
import sys
import time as clock

import numpy as np
import pandas as pd

from registry_check import registry
from rich_check import OUT, splits
from tabpfn_check import TabPFNRegressor, W, residual
from tabpfn import TabPFNClassifier

OPT = dict(device="cpu", random_state=0, ignore_pretraining_limits=True)


def regress(a, y, b, n=4):
    return TabPFNRegressor(model_path=str(W), n_estimators=n, **OPT).fit(a.values, y).predict(b.values)


def by_day(a, T, E, b, days=(200, 300, 450, 700)):
    """P(progressed by day h), averaged. Patients censored before h have no known answer and are left out."""
    p = 0
    for h in days:
        y = (E == 1) & (T <= h)
        use = y | (T > h)
        m = TabPFNClassifier(model_path=str(W).replace("regressor", "classifier"), n_estimators=4, **OPT)
        p = p + m.fit(a[use].values, y[use].astype(int)).predict_proba(b.values)[:, 1] / len(days)
    return p


def deviance(E, T):
    """Symmetric version of the martingale residual, less dominated by long survivors."""
    m = residual(E, T)
    return np.sign(m) * np.sqrt(-2 * (m + np.where(E == 1, np.log(np.maximum(E - m, 1e-12)), 0)))


if __name__ == "__main__":
    part, only = sys.argv[1], sys.argv[2:]
    x, t, g = registry("train")
    time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values
    s = x.loc[:, :"DE_NOVO"].drop(columns="DE_NOVO")
    v = pd.concat([s, g["visits"], g["counts"]], axis=1)
    rows = []
    for k, (tr, te) in enumerate(splits(part, x, time, event)):
        if only and str(k) not in only:
            continue
        T, E, q = time[tr], event[tr], {}
        for n, f in {"dev": lambda: regress(s.iloc[tr], deviance(E, T), s.iloc[te]), "vc": lambda: regress(v.iloc[tr], residual(E, T), v.iloc[te]),
                     "day": lambda: by_day(s.iloc[tr], T, E, s.iloc[te])}.items():
            t0 = clock.time()
            q[n] = f()
            print(part, k, n, round(clock.time() - t0), "s", flush=True)
        rows.append(pd.DataFrame(q).assign(part=part, fold=k, time=time[te], event=event[te]))
    pd.concat(rows).to_parquet(OUT / f"regpfn_{part}{'_' + only[0] if only else ''}.parquet")
