import numpy as np


def allocation(r, h, guard=0.02):
    """Minimize sum R_i / pi_i subject to sum pi=h and g*h/n<=pi<=1. Here r=sqrt(R)."""
    n = len(r)
    if not 0 < guard <= 1 or not 0 < h <= n or not np.all(np.isfinite(r) & (r >= 0)):
        raise ValueError("infeasible")
    if h == n:
        return np.ones(n)
    if guard == 1.0 or np.max(r) == 0:
        return np.full(n, h / n)
    floor = guard * h / n
    if np.count_nonzero(r) + floor * np.sum(r == 0) <= h:
        return np.where(r > 0, 1.0, (h - np.count_nonzero(r)) / max(1, (r == 0).sum()))
    # Iterative threshold for the simultaneous cap and floor.
    r = r / r.max()
    free = r > 0
    t = 0.0
    for j in range(70):
        sat = r * t >= 1
        if j == 0:
            low = r == 0
        else:
            low = r * t <= floor
        free = ~(sat | low)
        s = r[free].sum()
        if s == 0:
            break
        u = (h - sat.sum() - floor * low.sum()) / s
        if u <= 0:
            break
        v = np.clip(r * u, floor, 1.0)
        if abs(v.sum() - h) < 1.0e-10:
            return v
        t = u
    # Monotone fallback handles widely separated tails
    a = 0.0
    b = 1.0
    while np.clip(r * b, floor, 1).sum() < h:
        b *= 2.0
    for _ in range(70):
        c = (a + b) / 2
        if np.clip(r * c, floor, 1).sum() < h:
            a = c
        else:
            b = c
    return np.clip(r * b, floor, 1)


def phaseplan(pi, order):
    """Return certainty indices, other indices in selection order, systematic edges."""
    full = np.flatnonzero(pi == 1.0)
    other = order[pi[order] < 1.0]
    mid = pi[other]
    h = round(mid.sum())
    edge = np.r_[0.0, np.cumsum(mid)]
    assert abs(edge[-1] - h) < 2.0e-8
    edge[-1] = h
    if len(mid):
        assert np.diff(edge).min() > 0 and np.diff(edge).max() < 1.0 + 1.0e-10
    return full, other, edge


def draw(phase, u):
    full, other, edge = phase
    if not 0 < u < 1:
        raise ValueError("open interval required")
    return np.r_[
        full, other[np.searchsorted(edge, u + np.arange(int(edge[-1])), side="right") - 1]
    ]
