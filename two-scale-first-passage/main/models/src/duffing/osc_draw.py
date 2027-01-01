from functools import lru_cache

import numpy as np
from numba import njit
from osc_band import mid
from osc_band import nom
from osc_band import th
from osc_cells import MESH
from osc_cells import interpolate_cells
from osc_cond import compactmap
from osc_cond import evaluate_directions
from osc_law import threshold
from osc_measure import angular_ratio
from osc_polar import density
from osc_polar import polar
from osc_polar import probcut
from osc_precision import pay, safe
from osc_screen import physics
from scipy.interpolate import CubicSpline
from scipy.special import logit


def sample_units(scores, m, u, eps):
    a = pay(safe(scores, eps), m)
    s = np.cumsum(a)
    s[-1] = float(m)
    ids = np.searchsorted(s, np.arange(m) + u, side="right")
    if len(ids) != m or np.any(np.diff(ids) < 1):
        raise ArithmeticError("inclusion")
    return ids, a[ids]


def weighted_profile(Y, G, q):
    # Integrate every crossing of an interval-wise linear approximation under the true amplitude CDF.
    cols = []
    for k in range(3):
        edge = threshold[k] - mid[k]
        status = Y >= edge
        i, j = np.where(status[:, :-1] != status[:, 1:])
        t = G[i, j] + (G[i, j + 1] - G[i, j]) * (edge - Y[i, j]) / (Y[i, j + 1] - Y[i, j])
        p = np.bincount(
            i, weights=np.where(status[i, j + 1], 1.0, -1.0) * probcut(t), minlength=len(Y)
        )
        p += status[:, 0] * probcut(G[:, 0]) + (~status[:, -1]) * probcut(G[:, -1])
        cols.append(p / q)
    return np.column_stack(cols)


@njit(cache=True)
def sign_at(y, g, i, x):
    a = np.empty(len(x))
    for j in range(len(x)):
        t = x[j]
        if t < 1.5:
            a[j] = -1.0e6
        elif t > 5.5:
            a[j] = 1.0e6
        else:
            a[j] = interpolate_cells(y[i[j]], g[i[j]], t)[0]
    return a


@lru_cache(None)
def inverse_cdf():
    # Use the monotone logit of the survival probability. Newton updates remove interpolation error.
    a = np.linspace(-5.6, 9.25, 24001)
    p = probcut(a)
    return CubicSpline(logit(p[::-1]), a[::-1])


def invert(u):
    # u is a survival probability from the excitation law.
    assert u.max() < 1.0 and u.min() > 0.0
    z = logit(u)
    s = inverse_cdf()(z)
    a = (z >= inverse_cdf().x[0]) & (z <= inverse_cdf().x[-1])
    if not np.all(a):
        from scipy.optimize import brentq

        for k in np.flatnonzero(~a):
            s[k] = brentq(lambda t: probcut(t) - u[k], -9.5, 9.5)
    s += (probcut(s) - u) / density(s)
    if not np.isfinite(s).all():
        raise ArithmeticError("inverse CDF")
    return s
