from functools import lru_cache

import numpy as np
from numba import njit
from osc_band import mid
from osc_band import nom
from osc_cells import MESH
from osc_draw import sign_at
from osc_law import forecast
from osc_law import threshold
from osc_polar import probcut
from osc_predict import ref0
from osc_profile_pilot import (
    amplitude_fit,
    amplitude_projection,
    cell_centers,
    profile_guides,
)


def amplitude_knots(v, q, m):
    return profile_guides(cell_centers(v, q, 0), m, 0.26, 0.8)


def coarse_fields(v, y, q, G):
    p = amplitude_projection(y, G)
    pred = np.exp(v[:, :3])
    aux = 0.88 * p + 0.12 * pred
    # Include amplitude and measured peak; use a relative transform at each threshold.
    feat = np.c_[
        v,
        np.log(q),
        G,
        y,
        np.log(p + 0.002),
        np.arcsinh((p - pred) / (pred + 0.05)),
        np.diff(y, axis=1) / np.diff(G, axis=1),
    ]
    norm = np.sqrt(np.mean((aux / ref0) ** 2, axis=1)) + 0.035
    return feat, aux, norm


@lru_cache(None)
def profile_fit(key):
    with np.load(amplitude_fit / f"coarse_{key}.npz") as f:
        return dict(f)


def predict_profile(v, y, q, G):
    b = profile_fit(y.shape[1])
    feat, base, norm = coarse_fields(v, y, q, G)
    score = forecast(b, np.clip(feat, b["loc"] - 12.0 * b["sd"], b["loc"] + 12.0 * b["sd"]))
    mu = base + score[:, :3] * norm[:, None] * ref0
    dev = np.exp(np.clip(score[:, 3], -6.0, 2.5)) * norm / q
    return mu / q[:, None], dev
