"""Write kaggle/rank_average.ipynb. Run: python kaggle/build_notebook.py"""
import ast
import json
from pathlib import Path

SRC = Path(__file__).parents[1] / "src"


def source(file, *names):
    """Copy functions and constants out of src/, so the notebook cannot drift from the validated code."""
    text = (SRC / file).read_text(encoding="utf-8")
    found = {getattr(n, "name", None) or getattr(n.targets[0], "id", None): ast.get_source_segment(text, n)
             for n in ast.parse(text).body if isinstance(n, (ast.FunctionDef, ast.Assign))}
    return "\n\n".join(found[n] for n in names)


CELLS = [("markdown", """# Day 99 progression risk: prior Cox + TabPFN v2 + pair ranker

Three models trained on the 1,146 registry patients, averaged by rank inside each `STUDYTYPE`.

- **Ridge Cox** on 31 clinical features. Four openly named effects start from published hazard ratios instead of zero.
- **TabPFN v2** on 30 of those features. Its target is the martingale residual of a model without features, which is high for patients who progressed earlier than expected.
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
wheels = glob.glob(os.path.join(os.path.dirname(find("tabpfn-2.2.1-*.whl")), "*.whl"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *wheels], check=True)"""),
("code", """from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor

D = Path(find("sample_submission.csv")).parent
WEIGHTS = find("tabpfn-v2-regressor.ckpt")"""),
("markdown", "## Features\n\n`features` and `rich` leave out visit counts and missing flags, because they describe how a study records data. `extras` holds them for registry patients only."),
("code", source("baseline_cox.py", "features") + "\n\n" + source("rich_check.py", "rich")
         + "\n\n" + source("registry_check.py", "DAYS", "extras")),
("markdown", "## Models"),
("code", source("prior_cox.py", "PRIOR", "ridge_cox", "predict")),
("code", source("rich_check.py", "scale", "pairwise")),
("code", """def tabpfn_predict(xtr, time, event, xte):
    days = np.unique(time)
    hazard = np.cumsum([((time == d) & (event == 1)).sum() / (time >= d).sum() for d in days])
    residual = event - hazard[np.searchsorted(days, time)]
    m = TabPFNRegressor(model_path=WEIGHTS, n_estimators=4, device="cpu", random_state=0,
                        ignore_pretraining_limits=True)  # the CPU guard starts at 1,000 rows
    return m.fit(xtr.values, residual).predict(xte.values)"""),
("markdown", "## Predict and write the file\n\nA model failure stops the notebook. A silent fallback would produce a score for a different model."),
("code", """x, t = rich("train")
z, u = rich("test")
time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values.astype(int)
short = list(x.loc[:, :"DE_NOVO"])  # the 30 clinical features, then DE_NOVO

pred = pd.DataFrame({
    "cox": predict(x[short], time, event, z[short]),
    "pfn": tabpfn_predict(x[short[:-1]], time, event, z[short[:-1]]),
    "pair": pairwise(x, time, event, z, l2=.015, square=.3)}, index=z.index)

# Registry patients only: refit two of the models with facts that do not carry over to the trial.
visits, counts = extras("train", x, t)
visits_test, counts_test = extras("test", z, u)
reg = u.STUDYTYPE == 2
pred.loc[reg, "cox"] = predict(x[short].join(counts), time, event, z[short].join(counts_test)[reg])
pred.loc[reg, "pair"] = pairwise(x.join(visits), time, event, z.join(visits_test)[reg], l2=.015, square=.3)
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
