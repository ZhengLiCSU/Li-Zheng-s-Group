from functools import lru_cache

import numpy as np
from numba import njit
from osc_band import X
from osc_band import mid
from osc_band import nom
from osc_band import th
from osc_generate import KNOTS
from osc_law import angular, forecast
from osc_law import get
from osc_law import threshold
from osc_polar import integrate
from osc_polar import polar
from osc_polar import polar_ctrl
from osc_polar import probcut
from osc_predict import fields, ref0
from osc_screen import physics
from scipy.special import gammaln

conditional_fit = X / "conditional_fit"


def compactmap(z, tag="fast"):
    b, u = fields(get(tag), angular(z))
    return np.c_[np.log(b), u, z[:, :2]]


def conditional_fields(v, y, q, ix):
    # Control scale uses only inputs, angular projection and measured LF knots.
    pred = np.exp(v[:, :3])
    if len(ix):
        proj = angular_proj(y, ix)
        p0 = np.maximum(proj, 0.0)
        aux = 0.85 * p0 + 0.15 * pred
        feat = np.column_stack(
            [v, np.log(q), y, np.log(p0 + 0.002), np.arcsinh((p0 - pred) / (pred + 0.05))]
        )
    else:
        aux = pred
        feat = np.column_stack([v, np.log(q)])
    norm = np.sqrt(np.mean((aux / ref0) ** 2, axis=1)) + 0.035
    return feat, aux, norm


def angular_proj(y, ix):
    t = KNOTS[ix]
    v = y
    if ix[0] != 0:
        v = np.c_[v[:, 0] - 0.45 * (t[0] - KNOTS[0]), v]
        t = np.r_[KNOTS[0], t]
    if ix[-1] != 64:
        v = np.c_[v, v[:, -1] + 0.45 * (KNOTS[-1] - t[-1])]
        t = np.r_[t, KNOTS[-1]]
    return polar_ctrl(v, t, np.ones(len(v)), mid)


@lru_cache(None)
def cfg(key):
    with np.load(conditional_fit / f"model_{key}.npz") as f:
        return {k: f[k] for k in f}


def evaluate_directions(key, v, y, q):
    b = cfg(key)
    x, base, norm = conditional_fields(v, y, q, b["ix"])
    score = forecast(b, np.clip(x, b["loc"] - 12.0 * b["sd"], b["loc"] + 12.0 * b["sd"]))
    mu = base + score[:, :3] * norm[:, None] * ref0
    dev = np.exp(np.clip(score[:, 3], -6.0, 2.5)) * norm / q
    return mu / q[:, None], dev
