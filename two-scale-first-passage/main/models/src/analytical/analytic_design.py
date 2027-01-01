import numpy as np, sys
from pathlib import Path
from scipy.special import ndtr, ndtri

D = Path(__file__).resolve().parent
DIR = D / "examples/Analytical/Analytical"
sys.path.insert(0, str(DIR))
from benchmark import BOUNDS, Proposal, peak

R = D / "analytical"
nom = np.array([0.001, 0.0001, 1e-05])
q0 = Proposal()
qT = Proposal(offset=0.0)


def contours(x):
    return np.stack(
        [np.stack([np.interp(x, qT.x, y) for y in qT.y[:, s, :].T], 1) for s in range(2)], 1
    )


def qxratio(x):
    return (
        q0.eta
        + (1.0 - q0.eta) * np.exp(0.5 * (x * x - ((x - q0.mu) / q0.sigma) ** 2)) / q0.sigma
    )


def lhs(n, rng):
    return (rng.permutation(n) + rng.random(n)) / n


def outer(n, rng, kind="plain"):
    if kind == "plain":
        b = rng.random(n) < q0.eta
        x = rng.normal(size=n)
        x = np.where(b, x, q0.mu + q0.sigma * x)
        return x, qxratio(x)
    if kind == "balanced":
        x = ndtri(lhs(n, rng))
        b = lhs(n, rng) < q0.eta
        x = np.where(b, x, q0.mu + q0.sigma * x)
        return x, qxratio(x)
    if kind == "event" or kind == "slab":
        # Exact density from piecewise-constant mass over short Gaussian intervals.
        xe = np.r_[-np.inf, np.linspace(-6.5, 6.5, 261), np.inf]
        xm = np.r_[-6.6, (xe[1:-2] + xe[2:-1]) / 2, 6.6]
        W = np.where(xe[:-1] > 0, ndtr(-xe[:-1]) - ndtr(-xe[1:]), np.diff(ndtr(xe)))
        c = contours(xm)
        S = (
            ndtr(-c)
            if kind == "event"
            else ndtr(-np.maximum(c - 0.008, 0.0)) - ndtr(-c - 0.008)
        )
        R = (S / nom).sum((1, 2))
        mass = 0.06 + 0.94 * R / (W @ R)
        prob = W * mass
        bins = np.searchsorted(np.cumsum(prob), lhs(n, rng))
        r = rng.random(n)
        x = np.where(
            xe[bins] > 0,
            -ndtri(ndtr(-xe[bins + 1]) + W[bins] * r),
            ndtri(ndtr(xe[bins]) + W[bins] * r),
        )
        assert np.all(x >= xe[bins]) and np.all(x <= xe[bins + 1])
        return x, mass[bins]
    raise ValueError(kind)


def tail_coeff(x):
    # At a given x, compute all conditional mixture weights under the archived law
    t = qxratio(x)
    guard = q0.eta / t
    return guard


def old(x, rng):
    c = contours(x)
    n = len(x)
    y = -ndtri(0.5 * rng.random(n))
    h = rng.integers(3, size=n)
    s = rng.integers(2, size=n)
    free = rng.random(n) < tail_coeff(x)
    lim = np.maximum(c[np.arange(n), s, h] - q0.offset, 0.0)
    g = np.where(free, 0.0, lim)
    y = -ndtri(ndtr(-g) * rng.random(n)) * np.where(s == 1, -1.0, 1.0)
    return y, 1.0 / q0.weight(np.c_[x, y]) / qxratio(x)
