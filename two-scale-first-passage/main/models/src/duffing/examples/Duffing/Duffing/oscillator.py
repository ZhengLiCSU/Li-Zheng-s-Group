import os

for t in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[t] = "1"
import numpy as np
from numba import njit
from functools import lru_cache


@lru_cache
def knots(n):
    t = np.linspace(0.0, 10.0, 2 * n + 1)
    w = 2 * np.pi * np.linspace(0.5, 2.1, 8)
    return (
        np.sin(w[:, None] * t),
        np.cos(w[:, None] * t),
        np.sin(np.pi * t / 10.0) ** 2 / np.sqrt(8),
    )


@njit(cache=True, fastmath=False, inline="always")
def g(u, v, k, c, F):
    return F - c * v - k * u * (1.0 + 0.70 * (u / 0.055) ** 2)


@njit(cache=True, fastmath=False)
def evolve(k, c, F, n, stride, save):
    m = len(k)
    u = np.zeros(m)
    v = np.zeros(m)
    peak = np.zeros(m)
    res = np.zeros((m, 2, 1 + (n // save if save else 0)))
    h = 10.0 / n
    for j in range(n):
        for i in range(m):
            U = u[i]
            V = v[i]
            l = g(U, V, k[i], c[i], F[2 * j, i])
            a = V + h * l * 0.5
            b = g(U + h * V * 0.5, a, k[i], c[i], F[2 * j + 1, i])
            d = V + h * b * 0.5
            e = g(U + h * a * 0.5, d, k[i], c[i], F[2 * j + 1, i])
            p = V + h * e
            q = g(U + h * d, p, k[i], c[i], F[2 * j + 2, i])
            u[i] = U + h * (V + 2 * a + 2 * d + p) / 6.0
            v[i] = V + h * (l + 2 * b + 2 * e + q) / 6.0
        if (j + 1) % stride == 0:
            for i in range(m):
                peak[i] = max(peak[i], abs(u[i] / 0.055), abs(v[i] / 0.38))
        if save and (j + 1) % save == 0:
            for i in range(m):
                res[i, 0, (j + 1) // save] = u[i] / 0.055
                res[i, 1, (j + 1) // save] = v[i] / 0.38
    return peak, res


def solve(z, n=5120, save=0):
    s, co, t = knots(n)
    stride = max(1, n // 640)
    v = []
    r = []
    for j in range(0, len(z), min(512, max(64, 340000 // n))):
        x = z[j : j + min(512, max(64, 340000 // n))]
        k = (2 * np.pi * 1.1) ** 2 * np.exp(0.12 * x[:, 0])
        c = 2 * 0.04 * 2 * np.pi * 1.1 * np.exp(0.15 * x[:, 1])
        F = s.T @ x[:, 3:11].T + co.T @ x[:, 11:].T
        F *= t[:, None]
        F *= 0.35 * np.exp(0.45 * x[:, 2])
        a, b = evolve(k, c, np.ascontiguousarray(F), n, stride, save)
        v.append(a)
        if save:
            r.append(b)
    y = np.concatenate(v)
    if not np.all(np.isfinite(y)):
        raise ValueError("invalid peak response")
    return (y, np.concatenate(r)) if save else y
