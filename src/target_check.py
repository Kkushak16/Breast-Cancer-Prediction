"""Do "progressed by day N?" models, or average progression-free time as a target, add to version 4?

Run: uv run --no-project --python 3.12 --with "scikit-survival,tabpfn==2.2.1,tabicl==2.2.1,catboost,xgboost,pyarrow" python src/target_check.py PART
PART is a fold seed, "shift", "check" (self-check) or "report PARTS". Fixed before any result: choose on seeds 8 to 10,
confirm one bundle on seeds 11 to 15. Result: neither gained 0.002, so none was kept
and seeds 11 to 15 are unused. Ideas (not code) from public notebooks, see docs/external_sources.md.
"""
import sys

import numpy as np
import pandas as pd

from metric import cindex
from rich_check import OUT, pairwise, scale, splits

HORIZONS = (180, 250, 350, 450, 600, 800, 1100)
YEARS = (99 + 365, 99 + 730, 99 + 1095)  # follow-up starts at day 99


def pseudo_rmst(time, event, tau):
    """Jackknife value of average progression-free time up to tau, one number per patient, censored or not."""
    grid = np.unique(time[time < tau])
    at = (time[:, None] >= grid).astype(float)
    hit = ((time[:, None] == grid) & (event[:, None] == 1)).astype(float)
    width = np.diff(np.r_[grid, tau])

    def area(n, d):
        return grid[0] + (np.cumprod(1 - d / np.maximum(n, 1), axis=-1) * width).sum(-1)
    n, d = at.sum(0), hit.sum(0)
    return len(time) * area(n, d) - (len(time) - 1) * area(n - at, d - hit)


def rmst_target(time, event):
    """Mean of the three standardised horizons, sign flipped so that high = progresses early."""
    z = np.column_stack([pseudo_rmst(time, event, tau) for tau in YEARS])
    return -((z - z.mean(0)) / z.std(0)).mean(1)


def by_day(xtr, time, event, xte):
    """One small CatBoost per day, weighted for patients whose follow-up ended early. Blanks become medians."""
    from catboost import CatBoostClassifier
    grid, med, p = np.unique(time), xtr.median(), 0
    cens = np.cumprod([1 - ((time == d) & (event == 0)).sum() / (time >= d).sum() for d in grid])
    g = lambda q: np.r_[1, cens][np.searchsorted(grid, q)].clip(.2)  # P(still followed just before q)
    for h in HORIZONS:
        y = (event == 1) & (time < h)
        use = y | (time >= h)
        m = CatBoostClassifier(iterations=250, depth=4, learning_rate=.035, l2_leaf_reg=12, random_seed=0, thread_count=4,
                               verbose=False, allow_writing_files=False)
        m.fit(xtr.fillna(med)[use], y[use].astype(int), sample_weight=1 / g(np.minimum(time[use], h)))
        p = p + m.predict_proba(xte.fillna(med))[:, 1] / len(HORIZONS)
    return p


def run(part):
    from huggingface_hub import hf_hub_download  # before tabpfn_check, which switches downloads off
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from tabicl import TabICLRegressor
    from prior_cox import predict
    from registry_check import registry
    from tabicl_check import CKPT
    from tabpfn_check import TabPFNRegressor, W, residual

    icl_w = hf_hub_download("jingang/TabICL", CKPT, revision="4dcd344ece2c00be9e831fdd35bed57b5ad83e19", local_files_only=True)
    x, t, g = registry("train")
    time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values
    v = x.loc[:, :"DE_NOVO"]
    s = v.drop(columns="DE_NOVO")
    hist = x.drop(columns=["WT_CHANGE", *[c for c in x if c.endswith("_MEAN")]])  # no visit measurements
    rows = []
    for k, (tr, te) in enumerate(splits(part, x, time, event)):
        T, E, p = time[tr], event[tr], {}
        for n, y in (("", residual(E, T)), ("_t", rmst_target(T, E))):
            p["pfn" + n] = TabPFNRegressor(model_path=str(W), n_estimators=4, device="cpu", random_state=0, ignore_pretraining_limits=True) \
                .fit(s.iloc[tr].values, y).predict(s.iloc[te].values)
            p["icl" + n] = TabICLRegressor(model_path=icl_w, allow_auto_download=False, n_estimators=8, device="cpu", random_state=0) \
                .fit(s.iloc[tr].values, y).predict(s.iloc[te].values)
        a, b = scale(x.iloc[tr], x.iloc[te])
        p["ridge_t"] = Ridge(alpha=300).fit(a, y).predict(b)
        p["tree_t"] = ExtraTreesRegressor(500, min_samples_leaf=10, max_features=.3, random_state=0, n_jobs=4).fit(a, y).predict(b)
        p["day"] = by_day(hist.iloc[tr], T, E, hist.iloc[te])
        for n, c, q in (("", v, x), ("_r", pd.concat([v, g["counts"]], axis=1), pd.concat([x, g["visits"]], axis=1))):
            p["cox" + n] = predict(c.iloc[tr], T, E, c.iloc[te])
            p["poly" + n] = pairwise(q.iloc[tr], T, E, q.iloc[te], .015, .3)
        rows.append(pd.DataFrame(p, index=te).assign(part=part, fold=k, time=time[te], event=event[te]))
        print(part, k, flush=True)
    pd.concat(rows).to_parquet(OUT / f"target_{part}.parquet")


def blends(d):
    """Version 4 and the fixed candidates, for registry (_r) and trial-safe models. A new part gets 20% of the vote."""
    r = d.groupby(["part", "fold"])[[c for c in d if c not in ("part", "fold", "time", "event")]].rank(pct=True)
    part = lambda s: s.groupby([d.part, d.fold]).rank(pct=True)
    head = part(r[["pfn_t", "icl_t", "ridge_t", "tree_t"]].mean(axis=1))
    out = {}
    for half, n in (("registry", "_r"), ("trial-safe", "")):
        base = r[["cox" + n, "pfn", "icl", "poly" + n]].mean(axis=1)
        out[half] = {"version 4": base, "+ day-N 20%": .8 * base + .2 * r.day,
                     "time target instead": r[["cox" + n, "pfn_t", "icl_t", "poly" + n]].mean(axis=1),
                     "+ time head 20%": .8 * base + .2 * head, "+ both, 20% each": .6 * base + .2 * r.day + .2 * head}
    return r.assign(head=head), out


def resampled(time, event, risks, n=500):
    """C-index of each risk on n patient resamples. Pairs are built once and weighted by how often a patient is drawn."""
    ok = (event[:, None] == 1) & ((time[:, None] < time) | ((time[:, None] == time) & (event == 0)))
    rng = np.random.default_rng(0)
    w = np.stack([np.bincount(rng.choice(len(time), len(time)), minlength=len(time)) for _ in range(n)]).astype(np.float32)
    total = ((w @ ok.astype(np.float32)) * w).sum(1, dtype=float)
    win = lambda r: np.where(ok, (np.sign(r[:, None] - r) + 1) / 2, 0).astype(np.float32)
    return [((w @ win(r)) * w).sum(1, dtype=float) / total for r in risks]


def report(parts):
    d = pd.concat([pd.read_parquet(OUT / f"target_{p}.parquet") for p in parts])
    pat, d = d.index, d.reset_index(drop=True)
    r, out = blends(d)
    per = lambda s: np.array([cindex(q.time, q.event, s[q.index]) for _, q in d.groupby(["part", "fold"])])
    print("alone:", {c: round(per(r[c]).mean(), 4) for c in r})
    for half, b in out.items():
        ref = per(b["version 4"])
        print(f"\n{half}, {len(ref)} splits")
        for n, s in b.items():
            c = per(s)
            line = f"{n:22s} {c.mean():.4f}  diff {(c - ref).mean():+.4f}  won {(c > ref).sum()}/{len(c)}"
            if n != "version 4" and "shift" not in parts:  # seeds reuse patients, so resample patients for the error range
                m = pd.DataFrame({"a": b["version 4"], "b": s, "time": d.time, "event": d.event}).groupby(pat).mean()
                ca, cb = resampled(m.time.values, m.event.values, (m.a.values, m.b.values))
                z = cb - ca
                line += f"  patients 95% {np.quantile(z, .025):+.4f} to {np.quantile(z, .975):+.4f}"
            print(line)


def check():
    rng = np.random.default_rng(0)
    time, event = rng.integers(100, 1500, 60).astype(float), rng.integers(0, 2, 60)
    for tau in YEARS:  # nobody censored: the jackknife value must be the patient's own time, cut at tau
        assert np.allclose(pseudo_rmst(time, np.ones(60), tau), np.minimum(time, tau))
    from sksurv.nonparametric import kaplan_meier_estimator
    t, s = kaplan_meier_estimator(event == 1, time)
    rmst = lambda tau: t[0] + (s[t < tau] * np.diff(np.r_[t[t < tau], tau])).sum()
    full, less = rmst(830), []
    for i in range(60):
        t, s = kaplan_meier_estimator(np.delete(event, i) == 1, np.delete(time, i))
        less.append(rmst(830))
    assert np.allclose(pseudo_rmst(time, event, 830), 60 * full - 59 * np.array(less))
    r, rng = rng.normal(size=60), np.random.default_rng(0)
    for c in resampled(time, event, [r], 20)[0]:  # must equal the plain metric on the drawn patients
        i = rng.choice(60, 60)
        assert abs(c - cindex(time[i], event[i], r[i])) < 1e-5
    print("target ok: matches direct Kaplan-Meier jackknife")


if __name__ == "__main__":
    a = sys.argv[1]
    check() if a == "check" else report(sys.argv[2].split(",")) if a == "report" else run(a)
