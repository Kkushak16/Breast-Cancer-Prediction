"""Domain-stratified Harrell C-index. Self-check: python src/metric.py"""
import numpy as np


def cindex(time, event, risk):
    """Same pairs as lifelines.concordance_index(time, -risk, event)."""
    t, e, r = np.asarray(time, float), np.asarray(event, int), np.asarray(risk, float)
    if not np.isfinite(r).all():
        raise ValueError("risk must be finite")
    # An event is comparable with anyone observed longer, or censored on the same day.
    pairs = (e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0)))
    if not pairs.any():
        raise ValueError("no comparable pairs")
    d = np.sign(r[:, None] - r)
    return float(((d + 1) / 2)[pairs].mean())


def score(study, time, event, risk):
    """Return (competition score, {study: C})."""
    s, t, e, r = map(np.asarray, (study, time, event, risk))
    if set(np.unique(s)) != {1, 2}:
        raise ValueError("score needs both STUDYTYPE 1 and 2")
    c = {k: cindex(t[s == k], e[s == k], r[s == k]) for k in (1, 2)}
    return (c[1] + c[2]) / 2, c


if __name__ == "__main__":
    from lifelines.utils import concordance_index

    rng = np.random.default_rng(0)
    for _ in range(50):  # few distinct values, so ties in time and risk are common
        t, e, r = rng.integers(100, 130, 80), rng.integers(0, 2, 80), rng.integers(0, 9, 80)
        assert abs(cindex(t, e, r) - concordance_index(t, -r, e)) < 1e-12
    s = np.repeat([1, 2], 40)
    base = score(s, t, e, r)[0]
    assert abs(base - score(s, t, e, r + 1000 * (s == 1))[0]) < 1e-12
    print("metric ok: matches lifelines, invariant to a study shift")
