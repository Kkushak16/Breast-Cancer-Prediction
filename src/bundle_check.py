"""Two last tests on version 4: similarity weighting, then one bundle on unused seeds.

Run: uv run --no-project --python 3.12 --with "scikit-survival,tabpfn==2.2.1,tabicl==2.2.1,catboost,xgboost,pyarrow" python src/bundle_check.py PART
PART is "weights", a fold seed (11 to 15), "shift", "check" or "report PARTS". Fixed before any result:
- weights: Cox and pair ranker train on patients who resemble the scored group. Needs +0.005 on the shift tests, 5 of 6 won.
- bundle: version 4 + 20% day-N, with TabPFN averaged over 16 and TabICL over 32 passes instead of 4 and 8.
  Needs +0.002 on seeds 11 to 15 and no loss under shift. Day-N alone missed 0.002 on seeds 8 to 10, so this is its retest.
Result: weighting changed the shift tests by -0.0005 (registry) and +0.0001 (trial-safe), won 3 of 6, and was dropped.
The bundle gained +0.0010 and +0.0015 on seeds 11 to 15, below the limit, and +0.0018 under shift (won 5 of 6). It was submitted as version 6 at the owner's request.
"""
import sys
import time as clock

import numpy as np
import pandas as pd

from metric import cindex
from rich_check import OUT, pairwise, splits
from target_check import by_day, resampled

HALVES = {"registry": "_r", "trial-safe": ""}
META = ("part", "fold", "time", "event")


def copies(xtr, xte, mean=2):
    """How often to repeat each training patient: odds of belonging to the scored group, cut at 5 times either way."""
    from sklearn.linear_model import LogisticRegression
    from rich_check import scale
    a, b = scale(xtr, xte)
    m = LogisticRegression(C=.1, max_iter=2000).fit(np.r_[a, b], np.r_[np.zeros(len(a)), np.ones(len(b))])
    w = np.exp(m.decision_function(a))
    w = np.clip(w / np.median(w), .2, 5)
    edge = np.round(np.cumsum(w / w.sum() * mean * len(a))).astype(int)  # whole numbers that keep the total
    return np.diff(np.r_[0, edge])


def inputs():
    from registry_check import registry
    x, t, g = registry("train")
    v = x.loc[:, :"DE_NOVO"]
    return x, t.PROGRESSDAY.values.astype(float), t.PROGRESS.values, {
        "": (v, x), "_r": (v.join(g["counts"]), x.join(g["visits"]))}


def save(rows, name):
    pd.concat(rows).to_parquet(OUT / f"{name}.parquet")


def weights():
    from history_check import load
    from prior_cox import predict
    x, time, event, sets = inputs()
    rows = []
    for k, (tr, te) in enumerate(splits("shift", x, time, event)):
        n = copies(sets[""][0].iloc[tr], sets[""][0].iloc[te])
        i, p = np.repeat(tr, n), {}
        for s, (c, q) in sets.items():
            p["cox" + s + "_new"] = predict(c.iloc[i], time[i], event[i], c.iloc[te], 100 * n.mean())
            p["poly" + s + "_new"] = pairwise(q.iloc[i], time[i], event[i], q.iloc[te], .015, .3)
        rows.append(pd.DataFrame(p, index=te).assign(fold=k, time=time[te]))
        print("weights", k, f"effective patients {n.sum() ** 2 / (n ** 2).sum():.0f} of {len(tr)}", flush=True)
    save(rows, "weights_shift")
    new, d = pd.concat(rows), load("shift")
    assert (new.index == d.index).all() and (new.time == d.time).all()
    d[[c for c in new if c.endswith("_new")]] = new.filter(like="_new")
    compare(d, lambda r, s: r[["cox" + s + "_new", "pfn", "icl", "poly" + s + "_new"]].mean(axis=1), "weighted")


def run(part):
    from huggingface_hub import hf_hub_download  # before tabpfn_check, which switches downloads off
    from tabicl import TabICLRegressor
    from prior_cox import predict
    from tabicl_check import CKPT
    from tabpfn_check import TabPFNRegressor, W, residual
    icl_w = hf_hub_download("jingang/TabICL", CKPT, revision="4dcd344ece2c00be9e831fdd35bed57b5ad83e19", local_files_only=True)
    x, time, event, sets = inputs()
    s = sets[""][0].drop(columns="DE_NOVO")
    hist = x.drop(columns=["WT_CHANGE", *[c for c in x if c.endswith("_MEAN")]])  # as in target_check.py
    old = OUT / f"bundle_{part}.parquet"
    rows = [q for _, q in pd.read_parquet(old).groupby("fold")] if old.exists() else []  # continue after a stop
    for k, (tr, te) in enumerate(splits(part, x, time, event)):
        if k in range(len(rows)):
            continue
        T, E, p, sec = time[tr], event[tr], {}, {}
        a, b, y = s.iloc[tr].values, s.iloc[te].values, residual(E, T)
        for n, few, many in (("pfn", 4, 16), ("icl", 8, 32)):
            for name, size in ((n, few), (n + "_big", many)):
                if part == "shift" and size == few:
                    continue  # saved earlier
                t0 = clock.time()
                m = TabPFNRegressor(model_path=str(W), n_estimators=size, device="cpu", random_state=0, ignore_pretraining_limits=True) \
                    if n == "pfn" else TabICLRegressor(model_path=icl_w, allow_auto_download=False, n_estimators=size, device="cpu", random_state=0)
                p[name] = m.fit(a, y).predict(b)
                sec[name] = round(clock.time() - t0)
        t0 = clock.time()
        p["day"] = by_day(hist.iloc[tr], T, E, hist.iloc[te])
        if part != "shift":
            for h, (c, q) in sets.items():
                p["cox" + h] = predict(c.iloc[tr], T, E, c.iloc[te])
                p["poly" + h] = pairwise(q.iloc[tr], T, E, q.iloc[te], .015, .3)
        rows.append(pd.DataFrame(p, index=te).assign(part=part, fold=k, time=time[te], event=event[te]))
        save(rows, f"bundle_{part}")  # after every split, so a stop loses little
        print(part, k, sec, "rest", round(clock.time() - t0), flush=True)


def load_part(part):
    d = pd.read_parquet(OUT / f"bundle_{part}.parquet")
    assert d.fold.nunique() == (6 if part == "shift" else 5), f"{part} is not finished"
    if part == "shift":
        from history_check import load
        q = load(part)
        assert (q.index == d.index).all() and (q.time == d.time).all()
        d[["cox", "cox_r", "poly", "poly_r", "pfn", "icl"]] = q[["cox", "cox_r", "poly", "poly_r", "pfn", "icl"]]
    return d


def compare(d, new, name):
    pat, d = d.index, d.reset_index(drop=True)
    r = d.groupby(["part", "fold"])[[c for c in d if c not in META]].rank(pct=True)
    per = lambda s: np.array([cindex(q.time, q.event, s[q.index]) for _, q in d.groupby(["part", "fold"])])
    for half, s in HALVES.items():
        base, cand = r[["cox" + s, "pfn", "icl", "poly" + s]].mean(axis=1), new(r, s)
        a, b = per(base), per(cand)
        line = f"{half:10s} {name:18s} {b.mean():.4f} against {a.mean():.4f}  diff {(b - a).mean():+.4f}  won {(b > a).sum()}/{len(a)}"
        if (d.part == "shift").all():
            line += f"  {(b - a).round(4).tolist()}"
        else:  # seeds reuse patients, so resample patients for the error range
            m = pd.DataFrame({"a": base, "b": cand, "time": d.time, "event": d.event}).groupby(pat).mean()
            za, zb = resampled(m.time.values, m.event.values, (m.a.values, m.b.values))
            line += "  patients 95% {:+.4f} to {:+.4f}, P(gain) {:.2f}".format(*np.quantile(zb - za, [.025, .975]), (zb > za).mean())
        print(line, flush=True)


def report(parts):
    d = pd.concat(map(load_part, parts))
    big = lambda r, s: r[["cox" + s, "pfn_big", "icl_big", "poly" + s]].mean(axis=1)
    compare(d, lambda r, s: .8 * big(r, s) + .2 * r.day, "BUNDLE (decides)")
    compare(d, big, "larger averages")
    compare(d, lambda r, s: .8 * r[["cox" + s, "pfn", "icl", "poly" + s]].mean(axis=1) + .2 * r.day, "day-N 20%")


def check():
    from prior_cox import predict
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(300, 4)))
    n = copies(x[:200], x[200:] + [2, 0, 0, 0])
    assert n.sum() == 400 and np.corrcoef(n, x[0][:200])[0, 1] > .5  # patients like the scored group count more
    time, event, i = rng.integers(100, 900, 200).astype(float), rng.integers(0, 2, 200), np.repeat(np.arange(200), 2)
    a, b = predict(x[:200], time, event, x[200:]), predict(x.iloc[i], time[i], event[i], x[200:], 200)
    assert np.allclose(a, b)  # everybody twice must change nothing
    print("bundle ok")


if __name__ == "__main__":
    a = sys.argv[1]
    {"check": check, "weights": weights}[a]() if a in ("check", "weights") else report(sys.argv[2].split(",")) if a == "report" else run(a)
