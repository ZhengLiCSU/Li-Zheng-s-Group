from functools import lru_cache

import numpy as np
from numba import njit
from osc_band import X
from osc_band import mid
from osc_band import nom
from osc_band import th
from osc_polar import integrate
from osc_polar import polar
from osc_polar import probcut
from osc_screen import physics
from scipy.special import expit
from scipy.special import gammaln

direction_fit = X / "direction_fit"
threshold = np.log(th)


def angular(z):
    # Symmetry-invariant input coefficients and the peak of the forcing envelope at 49 times.
    a = z[:, 3:]
    L = len(a)
    f = np.linspace(0.5, 2.1, 8)[:, None]
    t = np.linspace(1.0, 9.0, 49)[None]
    p = 2 * np.pi * f * t
    u = a[:, :8] @ np.sin(p) + a[:, 8:] @ np.cos(p)
    v = a[:, :8] @ (f * np.cos(p)) - a[:, 8:] @ (f * np.sin(p))
    i, j = np.tril_indices(16)
    xx = np.empty((L, 2 + 3 * 49 + len(i)))
    xx[:, :2] = z[:, :2]
    xx[:, 2:51] = abs(u)
    xx[:, 51:100] = abs(v)
    xx[:, 100:149] = u * v
    xx[:, 149:] = a[:, i] * a[:, j]
    return xx


def forecast(b, z, return_y=False):
    x = (z - b["loc"]) / b["sd"]
    y = x.astype("f")
    for k in range(int(b["layers"])):
        y = y @ b[f"w{k}"].T + b[f"b{k}"]
        if k + 1 < int(b["layers"]):
            y *= expit(y)
    pred = y.astype(float) * b["scale"] + b["cen"]
    return pred


@lru_cache(None)
def get(tag):
    with np.load(direction_fit / (tag + ".npz")) as f:
        return {k: f[k] for k in f}
