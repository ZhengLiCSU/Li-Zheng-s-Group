from pathlib import Path
import os, sys

D = Path(__file__).resolve().parent
os.environ["NUMBA_CACHE_DIR"] = str(D / "cacheHF")
sys.path.insert(0, str(D / "assets/code"))
from proposal import ANCHOR, sampler
from is_reference import MEANS
import numpy as np
from math import cos, exp, pi, sin, sqrt, tanh
from scipy.special import ndtr, owens_t
from numba import njit
from functools import lru_cache


@lru_cache(None)
def get():
    return sampler()


@njit(cache=True, fastmath=True)
def projections(z, M):
    n = len(z)
    L = M.shape[2]
    h = np.empty((n, L))
    a = np.empty((n, L))
    b = np.empty((n, L))
    r = np.empty((n, L))
    prev = np.zeros(32)
    for k in range(n):
        g = min(148.0, max(0.0, (z[k, 0] - 0.6) / 0.05))
        i = min(147, int(g))
        u = g - i
        s = min(4.0, max(-4.0, z[k, 3]))
        d = min(4.0, max(-4.0, z[k, 4]))
        T = min(0.45 / 0.18, max(0.05 / 0.18, exp(0.1 * z[k, 1])))
        V = min(0.45 / 0.15, max(0.03 / 0.15, exp(0.15 * z[k, 2])))
        p = 2 * pi * (0.5 + 0.16 * tanh(z[k, 5]))
        v = np.array([T * cos(p), T * sin(p), V * cos(p), V * sin(p)])
        norm = 1.0
        for j in range(L):
            ss = 0.0
            value = 0.0
            det = 0.0
            cr = 0.0
            for l in range(36):
                x = (1 - u) * (
                    M[i, 0, j, l]
                    + s * M[i, 1, j, l]
                    + s * s * M[i, 2, j, l]
                    + d * M[i, 3, j, l]
                    + d * d * M[i, 4, j, l]
                ) + u * (
                    M[i + 1, 0, j, l]
                    + s * M[i + 1, 1, j, l]
                    + s * s * M[i + 1, 2, j, l]
                    + d * M[i + 1, 3, j, l]
                    + d * d * M[i + 1, 4, j, l]
                )
                if l < 32:
                    ss += x * x
                    value += x * z[k, l + 6]
                    cr += x * prev[l]
                    prev[l] = x
                else:
                    det += v[l - 32] * x
            last = norm
            norm = max(1.0e-12, sqrt(ss))
            h[k, j] = value / norm
            a[k, j] = (1.0 - det) / (norm * T)
            b[k, j] = (1.0 + det) / (norm * T)
            r[k, j] = min(1.0, max(-1.0, cr / (last * norm))) if j % 86 else 0.0
    return h, a, b, r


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


def smoothcounts(h, a, b, tau, offset):
    A = a - offset
    B = b - offset
    scale = np.sqrt(1.0 + tau * tau)
    f = get().factor
    obs = (ndtr((h - A) / tau) + ndtr((-h - B) / tau)) * f
    mass = (ndtr(-A / scale) + ndtr(-B / scale)) * f
    return obs.reshape(len(h), 4, -1).sum(2), mass.reshape(len(h), 4, -1).sum(2)


def outer(z):
    """Ratios of all 18 normalized marginal measures to the anchor normal N(3.7,1) x phi_5."""
    s = get()
    b = s.bank
    idx = b.index(z)
    N = b.N[idx, :, :4]
    v2 = np.maximum(0.0, 1.0 - (N * N).sum(2))
    loc = np.einsum("ij,ikj->ik", z[:, 1:5], N) - b.B[idx]
    laws = []
    for law in s.base.q[1:]:
        h = ndtr((loc + law.shift) / np.sqrt(law.tau**2 + v2))
        t = (h * law.factor[idx]).sum(1) / law.tot[idx]
        laws.append(t * law.cell[idx] / b.base[idx])
    marg = np.array(laws).T
    return marg
