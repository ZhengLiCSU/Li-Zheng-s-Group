from functools import lru_cache

import numpy as np
from numba import njit
from osc_band import mid
from osc_band import nom
from osc_band import th
from osc_fast import base_grid, rhs
from osc_polar import integrate
from osc_polar import polar
from osc_polar import probcut
from osc_screen import physics
from scipy.special import gammaln

KNOTS = np.linspace(1.5, 5.5, 65)


@njit(cache=True, fastmath=False)
def along(path, g, k, C, h, n, step):
    nr, nc = g.shape
    u = np.zeros(nc)
    v = np.zeros(nc)
    peak = np.zeros((nr, nc))
    for a in range(nr):
        w = k[a]
        b = C[a]
        for j in range(nc):
            u[j] = v[j] = 0.0
        for t in range(n):
            x = path[a, t * 2]
            y = path[a, t * 2 + 1]
            z = path[a, t * 2 + 2]
            for j in range(nc):
                U = u[j]
                V = v[j]
                p = g[a, j]
                A = rhs(U, V, w, b, p * x)
                B = V + h * A * 0.5
                D = rhs(U + h * V * 0.5, B, w, b, p * y)
                E = V + h * D * 0.5
                F = rhs(U + h * B * 0.5, E, w, b, p * y)
                G = V + h * F
                H = rhs(U + h * E, G, w, b, p * z)
                u[j] = U + h * (V + 2.0 * B + 2.0 * E + G) / 6.0
                v[j] = V + h * (A + 2.0 * D + 2.0 * F + H) / 6.0
            if (t + 1) % step == 0:
                for j in range(nc):
                    peak[a, j] = max(peak[a, j], abs(u[j] / 0.055), abs(v[j] / 0.38))
    return peak


def response(z, ords, res=256):
    s, c, t = base_grid(res)
    k = (2.0 * np.pi * 1.1) ** 2 * np.exp(0.12 * z[:, 0])
    b = 2 * 0.04 * 2 * np.pi * 1.1 * np.exp(0.15 * z[:, 1])
    A = 0.35 * np.exp(0.45 * ords)
    if A.ndim == 1:
        A = np.tile(A, (len(z), 1))
    L = (z[:, 3:11] @ s.T + z[:, 11:] @ c.T) * t
    return along(
        np.ascontiguousarray(L),
        np.ascontiguousarray(A),
        k,
        b,
        10.0 / res,
        res,
        max(1, res // 640),
    )
