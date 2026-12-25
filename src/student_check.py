"""Does a survival-time model with Student-t errors add to version 4?

Run: uv run --no-project --python 3.12 --with "scikit-survival,xgboost,pyarrow" python src/student_check.py PART
PART is a fold seed, "shift", "check" (self-check) or "report PARTS". Version 4 comes from the files history_check.py
saved, so only the new model is trained. Fixed before any result: 4 degrees of freedom, the pair ranker's inputs, kernel
and penalty, 20% of the vote. The swap for the pair ranker is a side check and decides nothing.
Result: +0.0004 (registry) and +0.0007 (trial-safe) on seeds 8 to 10, below the 0.002 limit, so it is not in the model.
Idea (not code) from a public forum post, see docs/external_sources.md.
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import check_grad, minimize
from scipy.stats import t as student

from history_check import HALVES, load
from metric import cindex
from registry_check import registry
from rich_check import OUT, scale, splits
from target_check import resampled

DF = 4


def objective(u, y, event, l2):
    """Mean negative log likelihood of rho * y = b + s + error, with s = u @ w. Censored patients use P(error > z)."""
    n, c = u.shape

    def f(q):
        w, b, rho = q[:c], q[c], np.exp(q[c + 1])
        s = u @ w
        z = rho * y - b - s
        tail = student.logsf(z, DF)
        loss = -np.where(event == 1, student.logpdf(z, DF) + q[c + 1], tail).mean() + l2 / 2 * w @ w
        dz = np.where(event == 1, (DF + 1) * z / (DF + z ** 2), np.exp(student.logpdf(z, DF) - tail)) / n
        return loss, np.r_[l2 * w - u.T @ dz, -dz.sum(), (dz * rho * y).sum() - event.mean()]
    return f


def student_time(xtr, time, event, xte, l2=.015, square=.3):
    """Risk = minus the predicted standardised log time to progression."""
    a, b = scale(xtr, xte)
    gram = lambda u: (lambda k: k + square * k * k)(u @ a.T / a.shape[1])
    y = np.log(time)
    y = (y - y.mean()) / y.std()
    val, vec = np.linalg.eigh(gram(a))  # same model in the kernel's own axes, which L-BFGS can solve
    keep = val > val[-1] * 1e-10
    root = np.sqrt(val[keep])
    m = minimize(objective(vec[:, keep] * root, y, event, l2), np.zeros(keep.sum() + 2), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    if not m.success:
        raise RuntimeError(m.message)
    return -gram(b) @ (vec[:, keep] / root @ m.x[:-2])


def run(part):
    x, t, g = registry("train")
    time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values
    sets, rows = {"": x, "_r": pd.concat([x, g["visits"]], axis=1)}, []
    for k, (tr, te) in enumerate(splits(part, x, time, event)):
        p = {"time" + n: student_time(q.iloc[tr], time[tr], event[tr], q.iloc[te]) for n, q in sets.items()}
        rows.append(pd.DataFrame(p, index=te).assign(part=part, fold=k, time_=time[te], event=event[te]))
    pd.concat(rows).to_parquet(OUT / f"student_{part}.parquet")
    print(part, "saved", flush=True)


def joined(part):
    d, q = load(part), pd.read_parquet(OUT / f"student_{part}.parquet")
    assert (q.index == d.index).all() and (q.time_.values == d.time.values).all() and (q.fold.values == d.fold.values).all()
    return d.assign(aft=q.time.values, aft_r=q.time_r.values)


def report(parts):
    d = pd.concat(map(joined, parts))
    pat, d = d.index, d.reset_index(drop=True)
    r = d.groupby(["part", "fold"])[[c for c in d if c not in ("part", "fold", "time", "event")]].rank(pct=True)
    per = lambda s: np.array([cindex(q.time, q.event, s[q.index]) for _, q in d.groupby(["part", "fold"])])
    for half, n in HALVES.items():
        base = r[["cox" + n, "pfn", "icl", "poly" + n]].mean(axis=1)
        a = per(base)
        print(f"\n{half}, {len(a)} splits: version 4 {a.mean():.4f}, pair ranker {per(r['poly' + n]).mean():.4f}, Student-t {per(r['aft' + n]).mean():.4f}, "
              f"rank correlation with the pair ranker {r['aft' + n].corr(r['poly' + n]):.3f}")
        for name, s in {"+ Student-t 20%": .8 * base + .2 * r["aft" + n],
                        "swap for pair ranker": r[["cox" + n, "pfn", "icl", "aft" + n]].mean(axis=1)}.items():
            b = per(s)
            line = f"{name:21s} {b.mean():.4f}  diff {(b - a).mean():+.4f}  won {(b > a).sum()}/{len(a)}"
            if parts == ["shift"]:
                line += f"  per direction {(b - a).round(4).tolist()}"
            else:  # seeds reuse patients, so resample patients for the error range
                m = pd.DataFrame({"a": base, "b": s, "time": d.time, "event": d.event}).groupby(pat).mean()
                za, zb = resampled(m.time.values, m.event.values, (m.a.values, m.b.values))
                line += "  patients 95% {:+.4f} to {:+.4f}, P(gain) {:.2f}".format(*np.quantile(zb - za, [.025, .975]), (zb > za).mean())
            print(line)


def check():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 5))
    true = x[:, 0] - x[:, 1]
    days = np.exp(6 - .5 * true + .3 * rng.standard_t(DF, 300))
    stop = np.exp(rng.normal(6.3, .5, 300))
    time, event = np.minimum(days, stop), (days <= stop).astype(int)
    f = objective(x[:40], np.log(time[:40]) - 6, event[:40], .015)
    for _ in range(3):
        assert check_grad(lambda q: f(q)[0], lambda q: f(q)[1], rng.normal(0, .3, 7)) < 1e-5
    v = pd.DataFrame(x)
    p = student_time(v[:200], time[:200], event[:200], v[200:])
    assert np.corrcoef(p, true[200:])[0, 1] > .9  # high risk must mean early progression
    print("student ok")


if __name__ == "__main__":
    a = sys.argv[1]
    check() if a == "check" else report(sys.argv[2].split(",")) if a == "report" else run(a)
