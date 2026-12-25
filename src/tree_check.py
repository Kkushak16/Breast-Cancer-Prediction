"""Does a panel of boosted Cox models and extra trees add to version 4 for registry patients?

Run: uv run --no-project --python 3.12 --with "scikit-survival,xgboost,pyarrow" python src/tree_check.py PART
PART is a fold seed or shift. "report 8,9,10" and "report shift" print the comparison. Version 4 comes from
target_check.py and the earlier shift files, so only the trees are trained here.
Fixed before any result: one panel, one weight (20%), registry only. Masked columns stay numbered codes, all treated alike.
Result: -0.0007 on seeds 8 to 10 and 0.0000 under shift, so it is not in the model.
Idea (not code) from public notebooks, see docs/external_sources.md.
"""
import sys

import numpy as np
import pandas as pd

from baseline_cox import D
from metric import cindex
from prior_cox import predict
from registry_check import DAYS, registry
from rich_check import OUT, pairwise, splits
from target_check import resampled

# rounds, depth, learning rate, columns per tree
BOOSTERS = ((400, 2, .02, .5), (340, 2, .025, .3), (400, 2, .02, .2), (245, 3, .025, .3), (540, 1, .03, .5))


def wide(split):
    """Broad summaries of every table: levels and trends of each measurement, earlier treatment, visits and all codes."""
    x, t, g = registry(split)
    parts = [x, g["visits"], g["counts"], t.filter(regex=r"^(SAESOC|SAEHLG|CTCSOC|CTCHLG|MHSOC|MHHLG|CMATC)_").fillna(0),
             t[["STAGEBSL", "STAGEINITDAY", "AEACNRIB"]]]
    for n, day in DAYS.items():
        d = pd.read_csv(D / split / f"{n}.csv").sort_values(day)
        cols = [c for c in d.select_dtypes("number") if c not in (day, "HEIGHT")]
        q = d.groupby("USUBJID")
        early, late = d[d[day] <= 14].groupby("USUBJID")[cols].mean(), d[d[day] >= 56].groupby("USUBJID")[cols].mean()
        u = d[cols].sub(q[cols].transform("mean"))
        w = d[day] - q[day].transform("mean")
        slope = u.mul(w, axis=0).groupby(d.USUBJID).sum().div((w ** 2).groupby(d.USUBJID).sum().replace(0, np.nan), axis=0)
        for name, f in {"FIRST": q[cols].first(), "LAST": q[cols].last(), "MIN": q[cols].min(), "MAX": q[cols].max(), "AVG": q[cols].mean(),
                        "SLOPE": slope, "EARLY": early, "LATE": late, "CHANGE": late - early}.items():
            parts.append(f.reindex(x.index).add_prefix(f"{n}_").add_suffix(f"_{name}"))
    m = pd.read_csv(D / split / "PriorMED.csv")
    m["LEN"] = (m.PTMEDENDDAY.fillna(0).clip(upper=0) - m.PTMEDSTARTDAY).clip(lower=0)
    for c in ("PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"):
        for k, f in {"N": m.pivot_table(index="USUBJID", columns=c, values="LEN", aggfunc="size"),
                     "DAYS": m.pivot_table(index="USUBJID", columns=c, values="LEN", aggfunc="sum")}.items():
            parts.append(f.reindex(x.index).fillna(0).rename(columns=lambda v: f"{c}{v:.0f}_{k}"))
    a = pd.concat(parts, axis=1).astype(float).replace([np.inf, -np.inf], np.nan)
    return a.loc[:, ~a.columns.duplicated()], x, t, g


def panel(xtr, time, event, xte, clinical):
    """Equal vote of three members: five boosted Cox models, two extra-trees models, one boosted Cox on clinical facts."""
    import xgboost as xgb
    from sklearn.ensemble import ExtraTreesRegressor
    from sksurv.nonparametric import nelson_aalen_estimator
    keep = xtr.columns[(xtr.notna().sum() >= 30) & (xtr.nunique() > 1)]
    grid, hazard = nelson_aalen_estimator(event == 1, time)
    resid = event - hazard[np.searchsorted(grid, time)]
    rk = lambda p: pd.Series(p).rank(pct=True).values

    def boost(cols, rounds, depth, eta, frac, seed):
        d = xgb.DMatrix(xtr[cols], label=np.where(event == 1, time, -time))  # negative label = censored
        b = xgb.train({"objective": "survival:cox", "max_depth": depth, "eta": eta, "subsample": .7, "colsample_bytree": frac,
                       "min_child_weight": 8, "lambda": 8, "seed": seed, "nthread": 4}, d, rounds)
        return rk(b.predict(xgb.DMatrix(xte[cols]), output_margin=True))
    med = xtr[keep].median()
    trees = [rk(ExtraTreesRegressor(500, min_samples_leaf=leaf, max_features=.3, random_state=leaf, n_jobs=4)
                .fit(xtr[keep].fillna(med), resid).predict(xte[keep].fillna(med))) for leaf in (5, 12)]
    out = {"boost": sum(boost(keep, *b, i) for i, b in enumerate(BOOSTERS)), "trees": sum(trees),
           "clin": boost(clinical, *BOOSTERS[0], 9)}
    return out | {"panel": sum(rk(p) for p in out.values())}


def run(part):
    w, x, t, g = wide("train")
    time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values
    print("columns", w.shape[1], flush=True)
    v, rows = x.loc[:, :"DE_NOVO"], []
    cx, px = pd.concat([v, g["counts"]], axis=1), pd.concat([x, g["visits"]], axis=1)
    for k, (tr, te) in enumerate(splits(part, x, time, event)):
        T, E = time[tr], event[tr]
        p = panel(w.iloc[tr], T, E, w.iloc[te], list(x))
        if part == "shift":  # the seed files already hold these
            p["cox_r"], p["poly_r"] = predict(cx.iloc[tr], T, E, cx.iloc[te]), pairwise(px.iloc[tr], T, E, px.iloc[te], .015, .3)
        rows.append(pd.DataFrame(p, index=te).assign(part=part, fold=k, time=time[te], event=event[te]))
        print(part, k, flush=True)
    pd.concat(rows).to_parquet(OUT / f"tree_{part}.parquet")


def load(part):
    """Add version 4's saved predictions to the trees. Stops if the rows do not match."""
    d = pd.read_parquet(OUT / f"tree_{part}.parquet")
    for f, cols in ((("blend_shift", ["pfn"]), ("icl_shift", ["icl"])) if part == "shift" else ((f"target_{part}", ["cox_r", "pfn", "icl", "poly_r"]),)):
        q = pd.read_parquet(OUT / f"{f}.parquet")
        assert (q.time.values == d.time.values).all() and (q.fold.values == d.fold.values).all() and (q.event.values == d.event.values).all()
        d[cols] = q[cols].values
    return d


def report(parts):
    d = pd.concat(map(load, parts))
    pat, d = d.index, d.reset_index(drop=True)
    r = d.groupby(["part", "fold"])[["cox_r", "pfn", "icl", "poly_r", "boost", "trees", "clin", "panel"]].rank(pct=True)
    base = r[["cox_r", "pfn", "icl", "poly_r"]].mean(axis=1)
    new = .8 * base + .2 * r.panel
    per = lambda s: np.array([cindex(q.time, q.event, s[q.index]) for _, q in d.groupby(["part", "fold"])])
    print("alone:", {c: round(float(per(r[c]).mean()), 4) for c in r})
    a, b = per(base), per(new)
    print(f"version 4 {a.mean():.4f}  with panel 20% {b.mean():.4f}  diff {(b - a).mean():+.4f}  won {(b > a).sum()}/{len(a)}")
    if parts == ["shift"]:
        print("per direction", (b - a).round(4).tolist())
    else:
        m = pd.DataFrame({"a": base, "b": new, "time": d.time, "event": d.event}).groupby(pat).mean()
        ca, cb = resampled(m.time.values, m.event.values, (m.a.values, m.b.values))
        print("patients 95% {:+.4f} to {:+.4f}, P(gain) {:.2f}".format(*np.quantile(cb - ca, [.025, .975]), (cb > ca).mean()))


if __name__ == "__main__":
    report(sys.argv[2].split(",")) if sys.argv[1] == "report" else run(sys.argv[1])
