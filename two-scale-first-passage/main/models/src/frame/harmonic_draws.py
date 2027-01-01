import time

import numpy as np
from coupled_fit import screening
from design import D
from fc_opt import nom
from fd_online import M
from gaussian_pair import trunc
from numba import njit
from scipy.special import ndtr
from scipy.special import ndtri
from transfer import matrices
from wind_mixture import mixture


def replicas(z, mu, A, bundle, R, rng):
    norm, t, X, L = bundle
    n = len(z)
    K = L.shape[-1]
    C = np.cumsum(L.reshape(n, -1), 1)
    assert np.min(C[:, -1]) > 1.0e-8
    u = rng.random((n, R, 3))
    vals = u[:, :, 0] * C[:, -1:]
    pick = np.array([np.searchsorted(c, a, side="right") for c, a in zip(C, vals)]).reshape(-1)
    b, j = np.divmod(pick, K)
    comp = b % 2
    sgn = np.where(b < 2, 1.0, -1.0)
    rows = np.repeat(np.arange(n), R)
    v = rng.normal(size=(n * R, 32))
    d1 = A[rows, comp, j, :] * (sgn / norm[rows, comp, j])[:, None]
    x = X[rows, b, j]
    r = u.reshape(-1, 3)
    x1 = -ndtri(np.maximum(ndtr(-x) * r[:, 1], np.nextafter(0.0, 1.0)))
    ok = j > 0
    if ok.any():
        ix = rows[ok]
        lab = b[ok]
        l = j[ok]
        f = comp[ok]
        corr = t[ix, lab, l - 1]
        d2 = A[ix, f, l - 1, :] * (sgn[ok] / norm[ix, f, l - 1])[:, None]
        d2 = (d2 - d1[ok] * corr[:, None]) / np.sqrt(1.0 - corr * corr)[:, None]
        x1[ok], x2 = trunc(x[ok], X[ix, lab, l - 1], corr, L[ix, lab, l], rng)
        v[ok] += (x2 - (d2 * v[ok]).sum(1))[:, None] * d2
    v += (x1 - (d1 * v).sum(1))[:, None] * d1
    return v.reshape(n, R, 32)


@njit(cache=True)
def replicas_count(U, L):
    m, n = U.shape[:2]
    h = np.zeros((m, n))
    for i in range(m):
        for r in range(n):
            count = 0
            for c in range(2):
                x = 0.0
                for j in range(U.shape[-1]):
                    y = U[i, r, c, j]
                    if (y >= 1.0 and x < 1.0 and L[i, c, j] > 0.0) or (
                        y <= -1.0 and x > -1.0 and L[i, c + 2, j] > 0.0
                    ):
                        count += 1
                    x = y
            h[i, r] = 1.0 / max(1, count)
    return h
