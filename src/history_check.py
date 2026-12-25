"""Do stage-change and treatment-coverage facts add to version 4's Cox and pair ranker?

Run: uv run --no-project --python 3.12 --with "scikit-survival,xgboost,pyarrow" python src/history_check.py PART
PART is a fold seed, "shift", "check" (self-check) or "report PARTS". TabPFN and TabICL are unchanged, so their saved
predictions are reused. Fixed before any result: one batch of four facts, one setting, registry first, no picking of
single facts afterwards. Result: -0.0004 in both halves on seeds 8 to 10, and worse under shift, so none is in the model.
Idea (not code) from a public notebook, see docs/external_sources.md.
"""
import sys

import numpy as np
import pandas as pd

from baseline_cox import D
from metric import cindex
from prior_cox import predict
from registry_check import registry
from rich_check import OUT, pairwise, splits
from target_check import resampled

HALVES = {"registry": "_r", "trial-safe": ""}


def runs(m):
    """Merge overlapping treatments. One row per unbroken stretch, last day included, nothing after day 0."""
    m = m.dropna(subset=["PTMEDSTARTDAY"])
    a = m.PTMEDSTARTDAY.clip(upper=0)
    # A blank end counts as one day, as in version 4.
    d = pd.DataFrame({"id": m.USUBJID, "a": a, "b": np.maximum(m.PTMEDENDDAY.fillna(a).clip(upper=0), a) + 1}).sort_values(["id", "a"])
    seen = d.groupby("id").b.cummax().groupby(d.id).shift()
    d["run"] = (seen.isna() | (d.a > seen)).cumsum()
    return d.groupby(["id", "run"]).agg(a=("a", "min"), b=("b", "max")).reset_index("run", drop=True)


def facts(split, x, t):
    r = runs(pd.read_csv(D / split / "PriorMED.csv"))
    per = lambda s, f: s.groupby(level=0).agg(f).reindex(x.index).fillna(0)
    years = -t.STAGEINITDAY.clip(upper=0) / 365
    return pd.DataFrame({"STAGE_UP": t.STAGEBSL - t.STAGEINIT, "SITES_PER_YEAR": x.N_SITES / (years + 1),
                         "TREATED_5Y": per((r.b - r.a.clip(lower=-1825)).clip(lower=0), "sum") / 1826,
                         "LONGEST_RUN": np.log1p(per(r.b - r.a, "max"))})


def run(part):
    x, t, g = registry("train")
    f = facts("train", x, t)
    time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values
    v, rows = x.loc[:, :"DE_NOVO"], []
    sets = {"": (v, x), "_r": (pd.concat([v, g["counts"]], axis=1), pd.concat([x, g["visits"]], axis=1))}
    for k, (tr, te) in enumerate(splits(part, x, time, event)):
        T, E, p = time[tr], event[tr], {}
        for n, (c, q) in sets.items():
            p["cox" + n] = predict(c.iloc[tr], T, E, c.iloc[te])
            if part == "shift":  # the seed files already hold this
                p["poly" + n] = pairwise(q.iloc[tr], T, E, q.iloc[te], .015, .3)
            c, q = pd.concat([c, f], axis=1), pd.concat([q, f], axis=1)
            p["cox" + n + "_new"] = predict(c.iloc[tr], T, E, c.iloc[te])
            p["poly" + n + "_new"] = pairwise(q.iloc[tr], T, E, q.iloc[te], .015, .3)
        rows.append(pd.DataFrame(p, index=te).assign(part=part, fold=k, time=time[te], event=event[te]))
        print(part, k, flush=True)
    pd.concat(rows).to_parquet(OUT / f"history_{part}.parquet")


def load(part):
    """Add version 4's saved predictions. Stops if the rows or the refitted Cox do not match."""
    d = pd.read_parquet(OUT / f"history_{part}.parquet")
    for f, cols in ((("blend_shift", ["pfn"]), ("icl_shift", ["icl"])) if part == "shift" else ((f"target_{part}", ["pfn", "icl", "poly", "poly_r"]),)):
        q = pd.read_parquet(OUT / f"{f}.parquet")
        assert all((q[c].values == d[c].values).all() for c in ("time", "fold", "event"))
        if part != "shift":
            assert (q.index == d.index).all() and np.allclose(q[["cox", "cox_r"]], d[["cox", "cox_r"]])
        d[cols] = q[cols].values
    return d


def report(parts):
    d = pd.concat(map(load, parts))
    pat, d = d.index, d.reset_index(drop=True)
    r = d.groupby(["part", "fold"])[[c for c in d if c not in ("part", "fold", "time", "event")]].rank(pct=True)
    per = lambda s: np.array([cindex(q.time, q.event, s[q.index]) for _, q in d.groupby(["part", "fold"])])
    for half, n in HALVES.items():
        pairs = {m: (r[m + n], r[m + n + "_new"]) for m in ("cox", "poly")}
        pairs["version 4"] = [r[["cox" + n + e, "pfn", "icl", "poly" + n + e]].mean(axis=1) for e in ("", "_new")]
        print(f"\n{half}, {d.groupby(['part', 'fold']).ngroups} splits")
        for name, (a, b) in pairs.items():
            ca, cb = per(a), per(b)
            print(f"{name:10s} {ca.mean():.4f}  with facts {cb.mean():.4f}  diff {(cb - ca).mean():+.4f}  won {(cb > ca).sum()}/{len(ca)}")
        if parts == ["shift"]:
            print("per direction", (cb - ca).round(4).tolist())
        else:  # seeds reuse patients, so resample patients for the error range
            m = pd.DataFrame({"a": a, "b": b, "time": d.time, "event": d.event}).groupby(pat).mean()
            za, zb = resampled(m.time.values, m.event.values, (m.a.values, m.b.values))
            print("patients 95% {:+.4f} to {:+.4f}, P(gain) {:.2f}".format(*np.quantile(zb - za, [.025, .975]), (zb > za).mean()))


def check():
    m = pd.DataFrame({"USUBJID": list("aaaabc"), "PTMEDSTARTDAY": [-100, -90, -95, -20, -5, np.nan],
                      "PTMEDENDDAY": [-50, -80, -40, np.nan, 30, -1]})
    r = runs(m)  # a: one merged stretch of 61 days and one single day; b: cut at day 0; c: no start day, so no run
    assert (r.b - r.a).tolist() == [61, 1, 6] and list(r.index) == list("aab")
    for split in ("train", "test"):
        x, t, _ = registry(split)
        f = facts(split, x, t)
        assert list(f.index) == list(x.index) and f.TREATED_5Y.between(0, 1).all() and (f.LONGEST_RUN >= 0).all()
        if split == "train":
            print("rank correlation with version 4's closest column")
            for c, o in (("STAGE_UP", "STAGEINIT"), ("SITES_PER_YEAR", "LOG_DX"), ("TREATED_5Y", "MED_N"), ("LONGEST_RUN", "MED_FIRST_3Y")):
                print(f"{c:15s} {o:13s} {f[c].corr(x[o], method='spearman'):+.2f}  blank {f[c].isna().sum()}")
    print("history ok")


if __name__ == "__main__":
    a = sys.argv[1]
    check() if a == "check" else report(sys.argv[2].split(",")) if a == "report" else run(a)
