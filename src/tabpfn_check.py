"""Does TabPFN v2 add to the clinical Cox on identical folds? CPU, offline, telemetry off.

Run: uv run --no-project --python 3.12 --with scikit-survival,tabpfn==2.2.1 python src/tabpfn_check.py [seed ... | shift]
Weights: kagglehub model prior-labsai/tabpfn-v2-models/other/default/1
"""
import os
os.environ.update(TABPFN_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1")
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sksurv.nonparametric import nelson_aalen_estimator
from tabpfn import TabPFNRegressor

from baseline_cox import features, fit_predict, shift_groups
from metric import cindex

W = Path.home() / ".cache/kagglehub/models/prior-labsai/tabpfn-v2-models/other/default/1/tabpfn-v2-regressor.ckpt"


def residual(event, time):
    """Martingale residual of the null model: high = progressed earlier than expected."""
    grid, hazard = nelson_aalen_estimator(event == 1, time)
    return event - hazard[np.searchsorted(grid, time)]


rank = lambda p: p.argsort().argsort() / len(p)

if __name__ == "__main__":
    x, t = features("train")
    time, event = t.PROGRESSDAY.values, t.PROGRESS.values
    y = np.array(list(zip(event == 1, time)), dtype=[("e", bool), ("t", float)])
    strata = event * 4 + pd.qcut(time, 4, labels=False)
    if sys.argv[1:] == ["shift"]:
        splits = [(n, d, *(np.flatnonzero(m) for m in ((~g, g) if d == "score first" else (g, ~g))))
                  for n, g in shift_groups(x).items() for d in ("score first", "score second")]
    else:
        splits = [(s, k, tr, te) for s in map(int, sys.argv[1:] or ["0"]) for k, (tr, te) in
                  enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(x, strata))]
    print("split | Cox | TabPFN | rank blend")
    for a, b, tr, te in splits:
        m = TabPFNRegressor(model_path=str(W), n_estimators=4, device="cpu", ignore_pretraining_limits=True,
                            random_state=a if isinstance(a, int) else 0)  # CPU guard starts at 1,000 rows
        pfn = m.fit(x.iloc[tr].values, residual(event[tr], time[tr])).predict(x.iloc[te].values)
        cox = fit_predict(x.iloc[tr], y[tr], x.iloc[te])
        c = [cindex(time[te], event[te], p) for p in (cox, pfn, rank(cox) + rank(pfn))]
        print(a, b, *(f"{v:.4f}" for v in c), flush=True)
