"""Condition on the normal coordinate along each of two environment-dependent directions."""

from math import erfc
from numba import njit
import numpy as np


@njit(cache=True)
def cdf(x):
    return 0.5 * erfc(-x * 0.7071067811865476)


@njit(cache=True)
def interval(a, b):
    if a >= b:
        return 0.0
    if a > 0:
        return cdf(-a) - cdf(-b)
    return cdf(b) - cdf(a)


@njit(cache=True)
def prob1(t, b):  # r*b > t
    if abs(b) < 1.0e-14:
        if t < 0:
            return -1.0e60, 1.0e60
        return 1.0e60, -1.0e60
    if b > 0:
        return t / b, 1.0e60
    return -1.0e60, t / b


@njit(cache=True)
def oned(m, h, sg):
    # m[t] and h[t] are the deterministic and scalar coefficients of the same observable
    p = 0.0
    L = -1.0e60
    R = 1.0e60
    for c in range(m.shape[0]):
        prevl = -1.0e60
        prevr = 1.0e60
        for i in range(m.shape[1]):
            a, b = prob1(1.0 - sg * m[c, i], sg * h[c, i])
            p += interval(max(a, prevl), min(b, prevr))
            if a == -1.0e60:
                prevl = b
                prevr = 1.0e60
            elif b == 1.0e60:
                prevl = -1.0e60
                prevr = a
            else:
                prevl = -1.0e60
                prevr = 1.0e60
            L = max(L, prevl)
            R = min(R, prevr)
    return p, L, R


@njit(cache=True)
def weight(u, h, r):
    # Nonfailure set is a single interval in the scalar normal coordinate.
    m = u - r * h
    p1, l1, u1 = oned(m, h, 1.0)
    p2, l2, u2 = oned(m, h, -1.0)
    l = max(l1, l2)
    t = min(u1, u2)
    pu = 1.0 if l >= t else cdf(l) + cdf(-t)
    return pu / (p1 + p2) if p1 + p2 > 0 else 0.0


@njit(cache=True)
def allweights(U, H, R, pick):
    out = np.zeros(R.shape)
    for i in range(len(U)):
        if not pick[i]:
            continue
        for k in range(R.shape[1]):
            out[i, k] = weight(U[i], H[i, k], R[i, k])
    return out


def angular(z, mu, A, U):
    # Use the most exposed affine direction and an exposed, non-collinear direction.
    B = A.reshape(len(A), -1, A.shape[-1])
    s = np.maximum(1.0e-14, np.sqrt(np.einsum("ijk,ijk->ij", B, B)))
    d = np.maximum(0.0, 1.0 - np.abs(mu.reshape(len(A), -1))) / s
    i = np.arange(len(A))
    j = d.argmin(1)
    v = B[i, j] / s[i, j, None]
    H = np.einsum("ijk,ik->ij", B, v)
    r = H / s
    j2 = np.argmin(np.where(np.abs(r) < 0.99, d * d + 5 * r * r, np.inf), axis=1)
    u = B[i, j2] - H[i, j2, None] * v
    u = u / np.linalg.norm(u, axis=1)[:, None]
    V = np.stack([v, u], 1)
    np.testing.assert_allclose(np.einsum("ijk,ijk->ij", V, V), 1.0, atol=2.0e-10)
    HH = np.stack([H, np.einsum("ijk,ik->ij", B, u)], 1).reshape(
        len(A), 2, U.shape[1], U.shape[2]
    )
    R = np.einsum("nk,njk->nj", z[:, 6:], V)
    ev = np.concatenate([U >= 1.0, U <= -1.0], 1)
    ev[:, :, 1:] = ev[:, :, 1:] & (~ev[:, :, :-1])
    val = ev.sum((1, 2))
    pick = val > 0
    weights = allweights(U, HH, R, pick)
    assert np.isfinite(weights).all() and (weights >= 0.0).all() and (weights < 1.0001).all()
    return pick - val * weights.mean(1)
