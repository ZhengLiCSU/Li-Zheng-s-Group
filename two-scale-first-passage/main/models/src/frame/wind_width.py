from functools import lru_cache

import numpy as np
from design import D
from is_reference import MEANS


@lru_cache(None)
def anchor():
    v = np.load(D / "outer_law.npz")
    return v["p"], v["m"], v["v"]


def whiten(z, w, hit):
    weights, means, covs = anchor()
    ref = w[:, 0] * np.exp(-z[:, 0] * MEANS[0] + 0.5 * MEANS[0] ** 2)
    factor = hit * ref
    Z = z[:, :6]
    sq = np.sum(Z * Z, axis=1)
    O = []
    T = []
    ZZ = []
    for i, m in enumerate(means):
        v = covs[i]
        P = np.linalg.inv(v)
        x = Z - m
        g = x @ P
        r = (g * x).sum(1)
        t = g[:, 0] / np.sqrt(P[0, 0])
        f = 0.5 * (sq - r + t * t - np.linalg.slogdet(v)[1])
        O.append(factor * np.exp(f))
        T.append(t)
        a = x[:, 1:] @ np.linalg.inv(np.linalg.cholesky(v[1:, 1:])).T
        ZZ.append(a)
    return np.stack(O, 1), np.stack(T, 1), np.stack(ZZ, 1)


def cell(O, T, ZZ, width, offset=0.0, basis="const"):
    t = (T - offset) / width
    X = O * np.exp(-0.5 * t * t) / width
    out = [X - 1.0]
    if "t" in basis.split("+"):
        out.append(X * t)
    if "2" in basis.split("+"):
        out.append(X * (t * t - 1.0) / np.sqrt(2.0))
    if "e" in basis.split("+"):
        out.extend([X * ZZ[:, :, i] for i in range(5)])
    if "te" in basis.split("+"):
        out.extend([X * t * ZZ[:, :, i] for i in range(5)])
    return np.stack(out, 2)
