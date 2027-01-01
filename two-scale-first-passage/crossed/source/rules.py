"""Conditional Gaussian entry draws and fixed-size inclusion. Adapted from the common wind solver."""

import numpy as np
from scipy.special import ndtr, ndtri, owens_t, log_ndtr, ndtri_exp, logsumexp


def laplace(x, y, r):
    """P(X>x,Y<=y) for two standardized Gaussians correlated by r."""
    a = np.maximum(np.abs(x), 1.0e-90)
    b = np.maximum(np.abs(y), 1.0e-90)
    q = np.where((x < 0) == (y < 0), r, -r)
    s = np.sqrt(np.maximum(1.0 - q * q, 1e-30))
    sx = ndtr(-a)
    sy = ndtr(-b)
    joint = 0.5 * (sx + sy) - owens_t(a, (b / a - q) / s) - owens_t(b, (a / b - q) / s)
    joint = np.maximum(0, np.minimum(joint, np.minimum(sx, sy)))
    return np.where(
        x >= 0,
        np.where(y >= 0, sx - joint, joint),
        np.where(y >= 0, 1.0 - sx - sy + joint, sy - joint),
    )


def pair_draw(x, y, r, jprob, rand):
    # P(X>x,Y<=y) under a bivariate standard Gaussian.
    # Invert this tail first, then the truncated conditional distribution of Y given X.
    target = np.maximum(rand[:, 0] * jprob, np.nextafter(0.0, 1.0))
    lo = x.copy()
    hi = -ndtri(target)
    for _ in range(48):
        mid = (lo + hi) * 0.5
        ok = laplace(mid, y, r) > target
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    t = (lo + hi) * 0.5
    e = (y - r * t) / np.sqrt(1.0 - r * r)
    u = ndtri(np.maximum(rand[:, 1] * ndtr(e), np.nextafter(0.0, 1.0)))
    return t, u


def trunc(x, y, r, jprob, rng):
    out = np.empty(len(x))
    sd = np.sqrt(1.0 - r * r)
    c = y / np.maximum(1.0e-9, r)
    a = np.maximum(c, x)
    v = np.minimum(0.0, (y - r * a) / sd)
    logG = log_ndtr(v)
    k = r / sd * np.exp(-v * v * 0.5 - 0.9189385332046727 - logG)
    rate = a + k
    # The non-tangent fallback follows exactly the inversion previously used in the study.
    use = (r > 0.2) & (rate > 0.40) & (np.abs(v) < 13.0)
    b = np.flatnonzero(~use)
    out2 = out.copy()
    if b.size:
        out[b], out2[b] = pair_draw(x[b], y[b], r[b], jprob[b], rng.random((len(b), 2)))
    ix = np.flatnonzero(use)
    if len(ix) == 0:
        return out, out2
    lower = np.where(x >= 0.0, ndtr(-x) - ndtr(-a), ndtr(a) - ndtr(x))
    upper = np.exp(-0.5 * a * a - 0.9189385332046727 + logG) / np.maximum(rate, 0.01)
    frac = lower / (lower + upper + 1.0e-300)
    keep = ix
    for loop in range(180):
        u = rng.random((len(ix), 3))
        tail = u[:, 0] >= frac[ix]
        if tail.any():
            J = ix[tail]
            # Conditional density of X above the breakpoint is bounded by f(a) exp(-rate*(X-a)).
            z = -np.log1p(-u[tail, 1]) / rate[J]
            out[J] = a[J] + z
        if (~tail).any():
            J = ix[~tail]
            rand = u[~tail, 1]
            p = np.where(
                x[J] >= 0.0, ndtr(-a[J]) + rand * lower[J], ndtr(x[J]) + rand * lower[J]
            )
            out[J] = np.where(x[J] >= 0.0, -1.0, 1.0) * ndtri(
                np.clip(p, 1.0e-300, 1.0 - 1.0e-16)
            )
        t = (y[ix] - r[ix] * out[ix]) / sd[ix]
        z = out[ix] - a[ix]
        accept = log_ndtr(t) - np.where(tail, logG[ix] - k[ix] * z + 0.5 * z * z, 0.0)
        if accept.max() > 1.0e-8:
            raise ArithmeticError("proposal envelope violated")
        ix = ix[np.log(np.maximum(1.0e-300, u[:, 2])) > accept]
        if not ix.size:
            break
    if len(ix):
        raise ArithmeticError("incomplete draws of bivariate event")
    t = (y[keep] - r[keep] * out[keep]) / sd[keep]
    out2[keep] = ndtri_exp(log_ndtr(t) + np.log(np.maximum(1.0e-300, rng.random(len(keep)))))
    if (
        not np.isfinite(out + out2).all()
        or not ((out >= x - 1.0e-9) & (r * out + sd * out2 <= y + 1.0e-9)).all()
    ):
        raise ArithmeticError("event mismatch")
    return out, out2


def em(x, w, k=4, seed=214, iterations=24, reg=0.02, factor=1.0, group=None):
    x = x[:, :6]
    n, d = x.shape
    rng = np.random.default_rng(seed)
    w = w / w.sum()
    if group is None:
        centres = x[rng.choice(n, size=k, p=w, replace=False)]
        part = np.eye(k)[
            np.argmin(np.sum((x[:, None] - centres[None, :]) ** 2, axis=2), axis=1)
        ]
    else:
        part = group
        k = part.shape[1]
    for j in range(iterations + 1):
        wk = w[:, None] * part
        prob = wk.sum(0)
        if not (prob > 1e-7).all():
            raise RuntimeError("collapse")
        mean = wk.T @ x / prob[:, None]
        cov = np.empty((k, d, d))
        Y = np.empty((n, k))
        for i in range(k):
            y = x - mean[i]
            C = (y.T * (wk[:, i] / prob[i])) @ y
            a, B = np.linalg.eigh(C)
            a = np.clip(a * factor + reg, 0.04, 1.55)
            cov[i] = (B * a) @ B.T
            P = (B / a) @ B.T
            Y[:, i] = np.log(prob[i]) - 0.5 * np.log(a).sum() - 0.5 * ((y @ P) * y).sum(1)
        part = np.exp(Y - logsumexp(Y, axis=1)[:, None])
    return prob / prob.sum(), mean, cov


def ratio(v, theta):
    prob, mean, cov = theta
    R = np.zeros(len(v))
    x = v[:, :6]
    for i, k in enumerate(prob):
        y = x - mean[i]
        R += k * np.exp(
            0.5
            * (
                (x * x).sum(1)
                - ((y @ np.linalg.inv(cov[i])) * y).sum(1)
                - np.linalg.slogdet(cov[i])[1]
            )
        )
    return R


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
