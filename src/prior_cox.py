"""Does pulling the Cox toward published effects help? Also trimmed feature sets and hidden tables.

Run: uv run --no-project --python 3.12 --with scikit-survival python src/prior_cox.py
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from baseline_cox import features, fit_predict, shift_groups
from metric import cindex

# Log hazard ratios per unit, fixed before any result was seen. Openly named columns only (RULES.md section 2).
# Sources: research_notes/.../prognostic_factors.md. Everything not listed is pulled toward zero.
PRIOR = {
    "ECOG_LAST": 0.35,    # ECOG >=1 against 0: HR 1.42
    "HISTGRAD": 0.20,     # grade III against I/II: HR 1.31
    "DE_NOVO": -0.21,     # de novo against recurrent: HR 0.81
    "MED_RECENCY": 0.50,  # short treatment-free interval: judgement, papers range wider
}


def ridge_cox(x, time, event, alpha, offset):
    """Newton fit, Breslow ties, penalty alpha/2 * |b|^2. The offset carries the prior."""
    o = np.argsort(-time, kind="stable")
    x, time, event, offset = x[o], time[o], event[o], offset[o]
    i = (np.searchsorted(-time, -time, side="right") - 1)[event == 1]
    b = np.zeros(x.shape[1])
    for _ in range(50):
        r = np.exp(x @ b + offset)
        s0, s1 = np.cumsum(r), np.cumsum(r[:, None] * x, axis=0)
        s2 = np.cumsum(r[:, None, None] * x[:, :, None] * x[:, None, :], axis=0)
        mean = s1[i] / s0[i, None]
        hess = (s2[i] / s0[i, None, None]).sum(0) - mean.T @ mean + alpha * np.eye(len(b))
        step = np.linalg.solve(hess, (x[event == 1] - mean).sum(0) - alpha * b)
        b += step
        if np.abs(step).max() < 1e-9:
            return b
    raise RuntimeError("Cox did not converge")


def predict(xtr, time, event, xte, alpha=100.0, prior=PRIOR):
    imp = SimpleImputer(strategy="median").fit(xtr)
    sc = StandardScaler().fit(imp.transform(xtr))
    a, b = (sc.transform(imp.transform(v)) for v in (xtr, xte))
    b0 = np.array([prior.get(c, 0.0) for c in xtr]) * sc.scale_
    return b @ (b0 + ridge_cox(a, time, event, alpha, a @ b0))


if __name__ == "__main__":
    x, t = features("train")
    x["DE_NOVO"] = (t.STAGEINIT == 8).astype(float)
    time, event = t.PROGRESSDAY.values.astype(float), t.PROGRESS.values
    base = x.drop(columns="DE_NOVO")
    y = np.array(list(zip(event == 1, time)), dtype=[("e", bool), ("t", float)])
    assert np.corrcoef(fit_predict(base, y, base), predict(base, time, event, base, prior={}))[0, 1] > 1 - 1e-6

    strata = event * 4 + pd.qcut(time, 4, labels=False)
    cv = [s for seed in range(5) for s in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, strata)]
    shift = [(np.flatnonzero(a), np.flatnonzero(b)) for g in shift_groups(x).values() for a, b in ((~g, g), (g, ~g))]
    rng = np.random.default_rng(0)
    small = [(p[:200], p[200:]) for p in (rng.permutation(len(x)) for _ in range(25))]

    noage = [c for c in x if c not in ("AGEGROUP", "MENOSTAT")]
    runs = {"baseline a=100": (base, 100, {}), "+DE_NOVO a=100": (x, 100, {}), "+DE_NOVO a=300": (x, 300, {}),
            "+DE_NOVO a=1000": (x, 1000, {}), "prior a=100": (x, 100, PRIOR), "prior a=300": (x, 300, PRIOR),
            "prior a=1000": (x, 1000, PRIOR), "prior only": (x, 1e7, PRIOR),
            "no age a=100": (x[noage], 100, {}), "no age, prior a=300": (x[noage], 300, PRIOR)}
    ref = None
    print(f"{'':22s} {'CV':>7s} {'diff':>7s} won/25 | {'shift':>6s} {'diff':>7s} won/6 | {'n=200':>6s} {'diff':>7s} won/25")
    for name, (v, a, p) in runs.items():
        s = [np.array([cindex(time[te], event[te], predict(v.iloc[tr], time[tr], event[tr], v.iloc[te], a, p))
                       for tr, te in part]) for part in (cv, shift, small)]
        ref = ref or s
        print(f"{name:22s} " + " | ".join(f"{m.mean():.4f} {(m - r).mean():+.4f} {(m > r).sum():3d}" for m, r in zip(s, ref)))

    print("\nHide one table from held-out patients (5x5 CV)")
    hide = {"none": {}, "ECOG": dict(ECOG_LAST=np.nan, ECOG_UP=np.nan), "VS": dict(WT_CHANGE=np.nan),
            "PriorMED": dict(MED_ANY=0, MED_RECENCY=0), "PriorSUR": dict(SUR_ANY=0, SUR_RECENCY=0),
            "PriorRAD": dict(RAD_ANY=0, RAD_RECENCY=0)}
    for name, h in hide.items():
        c = [np.mean([cindex(time[te], event[te], predict(x.iloc[tr], time[tr], event[tr], x.iloc[te].assign(**h), a, p))
                      for tr, te in cv]) for a, p in ((100, {}), (300, PRIOR))]
        print(f"{name:10s} no prior a=100 {c[0]:.4f}   prior a=300 {c[1]:.4f}")
