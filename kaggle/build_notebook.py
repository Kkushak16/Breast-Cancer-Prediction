"""Write kaggle/rank_average.ipynb. Run: python kaggle/build_notebook.py [feature to hide from trial models ...]"""
import ast
import json
import sys
from pathlib import Path

SRC = Path(__file__).parents[1] / "src"


def source(file, *names):
    """Copy functions and constants out of src/, so the notebook cannot drift from the validated code."""
    text = (SRC / file).read_text(encoding="utf-8")
    found = {getattr(n, "name", None) or getattr(n.targets[0], "id", None): ast.get_source_segment(text, n)
             for n in ast.parse(text).body if isinstance(n, (ast.FunctionDef, ast.Assign))}
    return "\n\n".join(found[n] for n in names)


CELLS = [("markdown", """# Day 99 progression risk: prior Cox + TabPFN v2 + TabICL v2 + pair ranker

Four models trained on the 1,146 registry patients, averaged by rank inside each `STUDYTYPE`.

- **Ridge Cox** on 31 clinical features. Four openly named effects start from published hazard ratios instead of zero.
- **TabPFN v2** on 30 of those features. Its target is the martingale residual of a model without features, which is high for patients who progressed earlier than expected.
- **TabICL v2** on the same 30 features and target. It is a second pretrained table model, so its mistakes differ a little.
- **Pair ranker** on 76 features with more detail on earlier treatment. It learns from pairs of patients whose order is known, and it can use products of two features.

**Registry patients get two extra feature groups.** The pair ranker also sees visit counts and missing flags, and the Cox also sees counts of side effects, past illnesses and other medicines. These describe how a study records data, so trial patients never get them.

There are no trial labels, so cross-validation says nothing direct about the trial half of the score.

Masked columns are used as numbered codes only. Runs offline on CPU. Built with PriorLabs-TabPFN.

The pair ranking and treatment timing ideas come from public notebooks in this competition, mainly [Frontier Program](https://www.kaggle.com/code/matterhorn3838/novartis-frontier-program). The code here is my own."""),
("code", """import glob, os, subprocess, sys
os.environ.update(TABPFN_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1")

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert hits, f"attach the input that holds {name}"
    return hits[0]

# --no-deps: everything else TabPFN needs is already in the Kaggle image.
wheels = [w for p in ("tabpfn-2.2.1-*.whl", "tabicl-2.2.1-*.whl") for w in glob.glob(os.path.join(os.path.dirname(find(p)), "*.whl"))]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *wheels], check=True)"""),
("code", """from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLRegressor
from tabpfn import TabPFNRegressor

D = Path(find("sample_submission.csv")).parent
WEIGHTS = find("tabpfn-v2-regressor.ckpt")
ICL_WEIGHTS = find("tabicl-regressor-v2-20260212.ckpt")"""),
("markdown", "## Features\n\n`features` and `rich` leave out visit counts and missing flags, because they describe how a study records data. `extras` holds them for registry patients only."),
("code", source("baseline_cox.py", "features") + "\n\n" + source("rich_check.py", "rich")
         + "\n\n" + source("registry_check.py", "DAYS", "extras")),
("markdown", "## Models"),
("code", source("prior_cox.py", "PRIOR", "ridge_cox", "predict")),
("code", source("rich_check.py", "scale", "pairwise")),
("code", """def residual(event, time):
    days = np.unique(time)
    hazard = np.cumsum([((time == d) & (event == 1)).sum() / (time >= d).sum() for d in days])
    return event - hazard[np.searchsorted(days, time)]

def tabpfn_predict(xtr, time, event, xte):
    m = TabPFNRegressor(model_path=WEIGHTS, n_estimators=4, device="cpu", random_state=0,
                        ignore_pretraining_limits=True)  # the CPU guard starts at 1,000 rows
    return m.fit(xtr.values, residual(event, time)).predict(xte.values)

""" + source("tabicl_check.py", "tabicl_predict")),
("markdown", "## Predict and write the file\n\nA model failure stops the notebook. A silent fallback would produce a score for a different model."),
("code", """x, t = rich("train")
z, u = rich("test")
time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values.astype(int)
short = list(x.loc[:, :"DE_NOVO"])  # the 30 clinical features, then DE_NOVO
visits, counts = extras("train", x, t)
visits_test, counts_test = extras("test", z, u)
TRIAL_DROP = __TRIAL_DROP__  # features that trial patients' models never see

pred = pd.DataFrame(index=z.index, columns=["cox", "pfn", "icl", "pair"], dtype=float)
for study in (1, 2):
    rows = u.STUDYTYPE == study
    a, b = (x.drop(columns=TRIAL_DROP), z[rows].drop(columns=TRIAL_DROP)) if study == 1 else (x, z[rows])
    s = [c for c in short if c in a]
    cox, pair = (a[s], b[s]), (a, b)
    if study == 2:  # facts that do not carry over to the trial
        cox, pair = (a[s].join(counts), b[s].join(counts_test)), (a.join(visits), b.join(visits_test))
    pred.loc[rows, "cox"] = predict(cox[0], time, event, cox[1])
    pred.loc[rows, "pfn"] = tabpfn_predict(a[s[:-1]], time, event, b[s[:-1]])
    pred.loc[rows, "icl"] = tabicl_predict(a[s[:-1]], time, event, b[s[:-1]], ICL_WEIGHTS)
    pred.loc[rows, "pair"] = pairwise(pair[0], time, event, pair[1], l2=.015, square=.3)
assert np.isfinite(pred.values).all()
risk = pred.groupby(u.STUDYTYPE).rank(pct=True).mean(axis=1)

ids = pd.read_csv(D / "sample_submission.csv").USUBJID
sub = pd.DataFrame({"USUBJID": ids, "prediction": risk.reindex(ids).values})
assert sub.USUBJID.is_unique and set(sub.USUBJID) == set(u.index) and np.isfinite(sub.prediction).all()
sub.to_csv("submission.csv", index=False)
print(len(sub), "rows written;", u.STUDYTYPE.value_counts().to_dict())""")]

CELLS = [(k, s.replace("__TRIAL_DROP__", repr(sys.argv[1:]))) for k, s in CELLS]
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"id": f"c{i}", "cell_type": k, "metadata": {}, "source": s.splitlines(True),
                 **({"outputs": [], "execution_count": None} if k == "code" else {})} for i, (k, s) in enumerate(CELLS)]}
if __name__ == "__main__":
    Path(__file__).with_name("rank_average.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
