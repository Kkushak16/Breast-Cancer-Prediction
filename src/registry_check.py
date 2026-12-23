"""Can the registry half gain from facts that are unsafe for trial patients, such as visit counts and missing flags?

Run: uv run --no-project --python 3.12 --with "scikit-survival,tabpfn==2.2.1,xgboost,pyarrow" python src/registry_check.py PART
PART is a fold seed: 0 to 2 compared the feature groups. "final3" fits only version 2 and the chosen model on fresh
seed 3, and "confirm 34567" prints that comparison. Masked columns stay numbered codes, all treated alike.
"""
import sys

import numpy as np
import pandas as pd

from baseline_cox import D
from metric import cindex
from prior_cox import PRIOR, predict
from rich_check import OUT, load, pairwise, rank, rich, splits

DAYS = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}


def extras(split, x, t):
    """Visit counts and missing flags, then safety and history counts. For STUDYTYPE 2 only."""
    v, c = pd.DataFrame(index=x.index), pd.DataFrame(index=x.index)
    for n, col in DAYS.items():
        d = pd.read_csv(D / split / f"{n}.csv")
        days = d.groupby("USUBJID")[col]
        v[n + "_N"] = np.log1p(days.size().reindex(x.index).fillna(0))
        v[n + "_LASTDAY"] = days.max().reindex(x.index).fillna(-30).clip(-30, 99)
        v[n + "_N_ON"] = np.log1p(d[d[col] > 0].groupby("USUBJID").size().reindex(x.index).fillna(0))
    for k in ("HISTGRAD", "STAGEINIT", "MENOSTAT", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3"):
        v[k + "_MISSING"] = x[k].isna().astype(float)
    v["ETHNIC_UNKNOWN"] = (t.ETHNIC == 97).astype(float)
    for k in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        c[k] = np.log1p(t[k].fillna(0))
    c["SAE_ANY"], c["CTC_ANY"] = (t.SAECOUNT > 0).astype(float), (t.CTCCOUNT > 0).astype(float)
    return v, c


def registry(split):
    """All feature groups that were compared. Only visits and counts were kept."""
    x, t = rich(split)
    v, c = extras(split, x, t)
    g = {"visits": v, "counts": c, "trends": pd.DataFrame(index=x.index)}
    tabs = {n: pd.read_csv(D / split / f"{n}.csv").sort_values(c) for n, c in DAYS.items()}
    for n, cols in {"VS": ["WEIGHT", "SYSBP", "HRTRATE"], "ECG": ["QTCFTIME", "RRINTERV"], "ECOG": ["ECOG"],
                    "QS1": ["SCORE1", "SCORE2", "SCORE3"], "QS2": ["SCORE4", "SCORE5"]}.items():
        for c in cols:
            d = tabs[n].dropna(subset=[c]).groupby("USUBJID")[c]
            g["trends"][c + "_LAST"], g["trends"][c + "_DIFF"] = d.last().reindex(x.index), (d.last() - d.first()).reindex(x.index)
    h = tabs["VS"].groupby("USUBJID")[["WEIGHT", "HEIGHT"]].median().reindex(x.index)
    g["trends"]["BMI"] = (h.WEIGHT / (h.HEIGHT / 100) ** 2).clip(12, 60)
    code = t.filter(regex=r"^(SAESOC|SAEHLG|CTCSOC|CTCHLG|MHSOC|MHHLG|CMATC)_").fillna(0)
    g["codes"] = np.log1p(code)
    return x, t, g


def run(part):
    x, t, g = registry("train")
    time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values
    short = list(x.loc[:, :"DE_NOVO"])
    sets = {"base": [], **{k: [k] for k in g}, "vis+cnt": ["visits", "counts"], "v+c+t": ["visits", "counts", "trends"], "all": list(g)}
    rows = []
    for k, (tr, te) in enumerate(splits(part, x, time, event)):
        T, E, p = time[tr], event[tr], {}
        # A code needs 10 training patients before it is used.
        common = g["codes"].columns[(g["codes"].iloc[tr] > 0).sum() >= 10]
        for name, use in sets.items():
            extra = [g[u][common] if u == "codes" else g[u] for u in use]
            a, b = pd.concat([x[short], *extra], axis=1), pd.concat([x, *extra], axis=1)
            p["cox_" + name] = predict(a.iloc[tr], T, E, a.iloc[te], 300 if "codes" in use else 100, PRIOR)
            p["poly_" + name] = pairwise(b.iloc[tr], T, E, b.iloc[te], .015, .3)
        rows.append(pd.DataFrame(p).assign(part=part, fold=k, time=time[te], event=event[te]))
        print(part, k, flush=True)
    pd.concat(rows).to_parquet(OUT / f"reg_{part}.parquet")


def final(part):
    """Version 2 (cox, pfn, poly) and the chosen registry model (cox_r, pfn, poly_r) on one seed."""
    from tabpfn_check import TabPFNRegressor, W, residual
    x, t, g = registry("train")
    time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values
    v = x.loc[:, :"DE_NOVO"]
    s, vr, xr = v.drop(columns="DE_NOVO"), pd.concat([v, g["counts"]], axis=1), pd.concat([x, g["visits"]], axis=1)
    rows = []
    for k, (tr, te) in enumerate(splits(part, x, time, event)):
        T, E = time[tr], event[tr]
        m = TabPFNRegressor(model_path=str(W), n_estimators=4, device="cpu", random_state=0, ignore_pretraining_limits=True)
        p = {"pfn": m.fit(s.iloc[tr].values, residual(E, T)).predict(s.iloc[te].values)}
        for n, c, q in (("", v, x), ("_r", vr, xr)):
            p["cox" + n] = predict(c.iloc[tr], T, E, c.iloc[te])
            p["poly" + n] = pairwise(q.iloc[tr], T, E, q.iloc[te], .015, .3)
        rows.append(pd.DataFrame(p, index=te).assign(part=part, fold=k, time=time[te], event=event[te]))
        print(part, k, flush=True)
    pd.concat(rows).to_parquet(OUT / f"regfinal_{part}.parquet")


def confirm(parts):
    d = pd.concat(pd.read_parquet(OUT / f"regfinal_{s}.parquet") for s in parts)
    for n in ("", "_r"):
        d["blend" + n] = sum(d.groupby(["part", "fold"])[m].rank(pct=True) for m in ("cox" + n, "pfn", "poly" + n))
    for a, b in (("cox", "cox_r"), ("poly", "poly_r"), ("blend", "blend_r")):
        c = np.array([[cindex(q.time, q.event, q[m]) for m in (a, b)] for _, q in d.groupby(["part", "fold"])])
        print(f"{a:6s} v2 {c[:, 0].mean():.4f}  registry {c[:, 1].mean():.4f}  diff {np.diff(c).mean():+.4f}  won {(np.diff(c) > 0).sum()}/{len(c)}")
    # Seeds reuse the same patients, so the honest error bar comes from resampling patients.
    m = d.groupby(level=0)[["time", "event", "blend", "blend_r"]].mean()
    f = lambda q: cindex(q.time, q.event, q.blend_r) - cindex(q.time, q.event, q.blend)
    rng = np.random.default_rng(0)
    b = [f(m.iloc[rng.choice(len(m), len(m))]) for _ in range(1000)]
    print(f"pooled v2 {cindex(m.time, m.event, m.blend):.4f}  diff {f(m):+.4f}  95% range {np.quantile(b, .025):+.4f} to {np.quantile(b, .975):+.4f}  P(gain) {np.mean(np.array(b) > 0):.2f}")


def report(parts):
    d = []
    for s in parts:
        q, old = pd.read_parquet(OUT / f"reg_{s}.parquet"), load(s)
        assert (q.time.values == old.time.values).all() and (q.fold.values == old.fold.values).all()
        d.append(q.assign(pfn=old.pfn.values))
    d = pd.concat(d)
    b = {"v2": ["cox_base", "pfn", "poly_base"]}
    for n in [c[4:] for c in d if c.startswith("cox_")]:
        b |= {f"cox {n}": ["cox_" + n], f"poly {n}": ["poly_" + n], f"blend {n}": ["cox_" + n, "pfn", "poly_" + n]}
    c = pd.DataFrame({n: [cindex(q.time, q.event, sum(rank(q[m].values) for m in ms)) for _, q in d.groupby(["part", "fold"])] for n, ms in b.items()})
    diff = c.sub(c.v2, axis=0)
    print(pd.DataFrame({"mean": c.mean(), "diff": diff.mean(), "won": (diff > 0).sum()}).round(4).to_string())


if __name__ == "__main__":
    a = sys.argv[1]
    if a in ("report", "confirm"):
        {"report": report, "confirm": confirm}[a](sys.argv[2])
    elif a.startswith("final"):
        final(a.removeprefix("final"))
    else:
        run(a)
