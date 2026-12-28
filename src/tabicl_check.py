"""Does TabICL v2 (BSD-3) add to version 3? A second pretrained table model, on the same splits.

Run: uv run --no-project --python 3.12 --with "scikit-survival,tabpfn==2.2.1,tabicl==2.2.1,pyarrow" python src/tabicl_check.py SEED|shift
Weights: huggingface.co/jingang/TabICL, tabicl-regressor-v2-20260212.ckpt
"""
import sys
import time as clock

import pandas as pd
from huggingface_hub import hf_hub_download  # before tabpfn_check, which switches downloads off
from tabicl import TabICLRegressor

from rich_check import OUT, rich, splits
from tabpfn_check import residual

CKPT = "tabicl-regressor-v2-20260212.ckpt"


def tabicl_predict(xtr, time, event, xte, weights, passes=8):
    m = TabICLRegressor(model_path=weights, allow_auto_download=False, n_estimators=passes, device="cpu", random_state=0)
    return m.fit(xtr.values, residual(event, time)).predict(xte.values)


if __name__ == "__main__":
    part = sys.argv[1]
    weights = hf_hub_download("jingang/TabICL", CKPT, revision="4dcd344ece2c00be9e831fdd35bed57b5ad83e19")
    x, t = rich("train")
    time, event, s = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values, x.loc[:, :"DE_NOVO"].drop(columns="DE_NOVO")
    rows = []
    for k, (tr, te) in enumerate(splits(part, x, time, event)):
        t0 = clock.time()
        p = {"icl": tabicl_predict(s.iloc[tr], time[tr], event[tr], s.iloc[te], weights),
             "icl_rich": tabicl_predict(x.iloc[tr], time[tr], event[tr], x.iloc[te], weights)}
        rows.append(pd.DataFrame(p, index=te).assign(part=part, fold=k, time=time[te], event=event[te]))
        print(part, k, round(clock.time() - t0), "s", flush=True)
        if len(sys.argv) > 2:
            sys.exit()
    pd.concat(rows).to_parquet(OUT / f"icl_{part}.parquet")
