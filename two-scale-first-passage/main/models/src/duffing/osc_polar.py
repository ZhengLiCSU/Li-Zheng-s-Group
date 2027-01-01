from functools import lru_cache

import numpy as np
import osc_density as dist
from numba import njit
from osc_band import mid
from osc_band import nom
from osc_band import th
from osc_screen import physics
from scipy.interpolate import CubicSpline
from scipy.special import gammaln
from scipy.special import ndtr


def polar(z):
    a = z.copy()
    a[:, 2] = 0.0
    a[:, 3:] *= 4.0 / np.linalg.norm(a[:, 3:], axis=1)[:, None]
    return a


def integrate(z, lo=0.17, hi=18.0, K=80):
    # Gauss-Legendre quadrature on the chi density, for pilot checks only.
    x, w = np.polynomial.legendre.leggauss(K)
    r = x * ((hi - lo) * 0.5) + (lo + hi) * 0.5
    w *= ((hi - lo) * 0.5) * np.exp(
        -r * r * 0.5 + 15.0 * np.log(r) - 7.0 * np.log(2.0) - gammaln(8.0)
    )
    J = dist.ORDER[:-1]
    Y = z[:, J].copy()
    Y[:, 2:] /= np.linalg.norm(Y[:, 2:], axis=1)[:, None]
    p0 = Y.copy()
    p0[:, 2:] = 0.0
    p1 = Y - p0
    m, chi, v, sd, t = dist.params()
    tot = np.zeros(len(Y))
    for k in range(len(m)):
        c = p0 - m[k, :-1]
        a = ((p1 @ chi[k]) * p1).sum(1) - 1.0
        b = ((c @ chi[k]) * p1).sum(1)
        d = ((c @ chi[k]) * c).sum(1) - (p0 * p0).sum(1)
        tot += np.exp(t[k] - 0.5 * d) * (
            np.exp(-0.5 * a[:, None] * (r * r) - b[:, None] * r) @ w
        )
    return tot


@lru_cache(None)
def chi_grid():
    # density of normalized log radius, transformed to the physical amplitude.
    g = np.arange(-10.0, 10.00001, 0.002)
    l = np.linspace(-12.0, 5.0, 341)
    r = 4 * np.exp(0.45 * l)
    w = (
        0.45
        * np.exp(16.0 * np.log(r) - 0.5 * r * r - 7 * np.log(2.0) - gammaln(8.0))
        * (l[1] - l[0])
    )
    assert abs(w.sum() - 1.0) < 1.0e-12
    a = g[:, None] - l
    P = ndtr(-a) @ w
    f = np.exp(-0.5 * a * a) @ w / np.sqrt(2.0 * np.pi)
    return CubicSpline(g, P), CubicSpline(g, f)


def probcut(x):
    return chi_grid()[0](x)


def density(x):
    return chi_grid()[1](x)


def polar_ctrl(z, grid, q, delta=mid):
    # Outside the two endpoints the approximate profile is zero at left and one at right.
    vals = []
    l = z[:, :-1]
    r = z[:, 1:]
    dx = np.diff(grid)
    for a, b in zip(np.log(th), delta):
        left = l + b >= a
        right = r + b >= a
        i, k = np.where(left != right)
        y = grid[k] + (a - b - l[i, k]) * dx[k] / (r[i, k] - l[i, k])
        P = np.bincount(i, np.where(right[i, k], 1.0, -1.0) * probcut(y), minlength=len(l))
        P += (z[:, 0] + b >= a) * probcut(grid[0])
        P += (z[:, -1] + b < a) * probcut(grid[-1])
        vals.append(P / q)
    return np.column_stack(vals) / nom
