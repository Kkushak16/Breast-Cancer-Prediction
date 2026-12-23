"""Run the notebook's code locally on a fake 920-patient test set and compare it with src/.

Run: uv run --no-project --python 3.12 --with "scikit-survival,tabpfn==2.2.1" python kaggle/check_notebook.py
"""
import json, os, shutil, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
import baseline_cox as base
import tabpfn_check as ref

tmp = Path(tempfile.mkdtemp())
shutil.copytree(base.D, tmp / "d", ignore=shutil.ignore_patterns("*.zip"))
rng = np.random.default_rng(0)
tr = pd.read_csv(tmp / "d/train.csv")
# Fake hidden test: training patients under new IDs, shuffled, 346 relabelled as trial. Not a score, only a run check.
pick = tr.sample(920, random_state=0)
new = {u: f"{i:016x}" for i, u in enumerate(pick.USUBJID)}
fake = pick.drop(columns=["PROGRESS", "PROGRESSDAY"]).assign(USUBJID=pick.USUBJID.map(new))
fake["STUDYTYPE"] = np.where(np.arange(920) < 346, 1, 2)
fake.to_csv(tmp / "d/test.csv", index=False)
for f in (tmp / "d/train").glob("*.csv"):
    v = pd.read_csv(f)
    v = v[v.USUBJID.isin(new)].assign(USUBJID=lambda q: q.USUBJID.map(new))
    v.to_csv(tmp / "d/test" / f.name, index=False)
fake[["USUBJID"]].assign(prediction=0.0).sample(frac=1, random_state=1).to_csv(tmp / "d/sample_submission.csv", index=False)

cells = [c for c in json.loads((ROOT / "kaggle/rank_average.ipynb").read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
paths = {"sample_submission.csv": str(tmp / "d/sample_submission.csv"), "tabpfn-v2-regressor.ckpt": str(ref.W)}
g = {"find": paths.__getitem__}
os.chdir(tmp)
for c in cells[1:]:  # cell 0 installs wheels, which only exist on Kaggle
    exec("".join(c["source"]), g)

base.D = tmp / "d"
bx, bt = base.features("train")
bz, _ = base.features("test")
pd.testing.assert_frame_equal(g["x"], bx, check_dtype=False)
pd.testing.assert_frame_equal(g["z"], bz, check_dtype=False)
y = np.array(list(zip(g["event"] == 1, g["time"])), dtype=[("e", bool), ("t", float)])
sk = base.fit_predict(bx, y, bz)
assert np.corrcoef(sk, g["pred"].cox)[0, 1] > 1 - 1e-6, np.corrcoef(sk, g["pred"].cox)
sub = pd.read_csv("submission.csv")
assert list(sub.columns) == ["USUBJID", "prediction"] and len(sub) == 920
back = {v: k for k, v in new.items()}
truth = tr.set_index("USUBJID").loc[sub.USUBJID.map(back)]
c = base.cindex(truth.PROGRESSDAY.values, truth.PROGRESS.values, sub.prediction.values)
assert c > 0.6, "risk direction is wrong"
print(f"notebook matches src; in-sample C {c:.3f} confirms direction only")
