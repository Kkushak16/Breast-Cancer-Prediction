"""Run the notebook's code locally on a fake 920-patient test set and compare it with src/.

Run: uv run --no-project --python 3.12 --with "scikit-survival,tabpfn==2.2.1,tabicl==2.2.1,catboost,pyarrow" python kaggle/check_notebook.py
"""
import json, os, shutil, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
import baseline_cox as base
import prior_cox
import registry_check as reg
import rich_check as rc
import tabicl_check as icl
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
paths = {"sample_submission.csv": str(tmp / "d/sample_submission.csv"), "tabpfn-v2-regressor.ckpt": str(ref.W),
         icl.CKPT: icl.hf_hub_download("jingang/TabICL", icl.CKPT, revision="4dcd344ece2c00be9e831fdd35bed57b5ad83e19")}
g = {"find": paths.__getitem__}
os.chdir(tmp)
for c in cells[1:]:  # cell 0 installs wheels, which only exist on Kaggle
    exec("".join(c["source"]), g)

base.D = rc.D = reg.D = tmp / "d"
bx, bt = rc.rich("train")
bz, bu = rc.rich("test")
pd.testing.assert_frame_equal(g["x"], bx)
pd.testing.assert_frame_equal(g["z"], bz)
sx, sz = (base.features(s)[0] for s in ("train", "test"))
assert g["short"] == [*sx, "DE_NOVO"]
v, w = sx.assign(DE_NOVO=bx.DE_NOVO), sz.assign(DE_NOVO=bz.DE_NOVO)
T, E = g["time"], g["event"]
trial = (bu.STUDYTYPE == 1).values
(tv, tc), (ev, ec) = reg.extras("train", bx, bt), reg.extras("test", bz, bu)
same = lambda a, b: np.corrcoef(a, b)[0, 1] > 1 - 1e-6
drop = g["TRIAL_DROP"]
cut = lambda q: q.drop(columns=drop)
for name, plain, extra in (("cox", prior_cox.predict(cut(v), T, E, cut(w)), prior_cox.predict(v.join(tc), T, E, w.join(ec))),
                           ("pair", rc.pairwise(cut(bx), T, E, cut(bz), .015, .3), rc.pairwise(bx.join(tv), T, E, bz.join(ev), .015, .3))):
    got = g["pred"][name].values
    assert same(plain[trial], got[trial]), f"{name}: trial model"
    assert same(extra[~trial], got[~trial]) and not same(plain[~trial], got[~trial]), f"{name}: registry model"
if "day" in g["pred"]:  # version 6
    from target_check import by_day
    hist = [c for c in bx if c != "WT_CHANGE" and not c.endswith("_MEAN")]
    assert same(by_day(bx[hist], T, E, bz[hist]), g["pred"]["day"].values), "day-N models"
    four = g["ranks"][["cox", "pfn", "icl", "pair"]].mean(axis=1)
    assert np.allclose(g["risk"], .8 * four + .2 * g["ranks"].day), "vote"
sub = pd.read_csv("submission.csv")
assert list(sub.columns) == ["USUBJID", "prediction"] and len(sub) == 920
back = {v: k for k, v in new.items()}
truth = tr.set_index("USUBJID").loc[sub.USUBJID.map(back)]
c = base.cindex(truth.PROGRESSDAY.values, truth.PROGRESS.values, sub.prediction.values)
assert c > 0.6, "risk direction is wrong"
print(f"notebook matches src; in-sample C {c:.3f} confirms direction only")
