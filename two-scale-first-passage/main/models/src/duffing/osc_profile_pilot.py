from functools import lru_cache

import numpy as np
from numba import njit
from osc_band import X
from osc_band import mid
from osc_band import nom
from osc_cells import MESH
from osc_cond import evaluate_directions
from osc_draw import invert, weighted_profile
from osc_draw import sign_at
from osc_law import threshold
from osc_polar import probcut

amplitude_fit = X / "amplitude_fit"


def cell_centers(x, q, style=0):
    v = x[:, :3].copy()
    if style in [1, 2]:
        a, _ = evaluate_directions(-1, x, np.empty((len(x), 0)), q)
        aw = np.log(np.maximum(1.0e-8, a * q[:, None]))
        v = 0.4 * v + 0.6 * np.clip(aw, v - 1, v + 1)
    s = invert(np.clip((np.exp(v) * nom).ravel(), 1.0e-9, 0.1)).reshape(-1, 3)
    return s


def profile_guides(c0, m, margin=0.30, tau=0.8):
    # Place knots around predicted excursion amplitudes with a lower bound on spacing.
    x, y, z = c0.T
    midp = (x + z) / 2.0
    z0 = 0.55 * (z - x) + 2.0 * margin
    w = np.clip(0.5 * (z - x) + margin, 0.5 * (m + 1) / 16.0, 1.9)
    p0 = np.clip(midp, 1.5 + w, 5.5 - w)
    y = np.clip(y, p0 - 0.38 * w, p0 + 0.38 * w)
    u = np.linspace(-1.0, 1.0, m)
    a = (1.0 - abs(u))[None, :]
    s = p0[:, None] + w[:, None] * u + tau * (y - p0)[:, None] * a
    b = np.rint((s - 1.5) * 16.0).astype(int)
    for k in range(1, m):
        b[:, k] = np.maximum(b[:, k], b[:, k - 1] + 1)
    b[:, -1] = np.minimum(b[:, -1], 64)
    for k in range(m - 2, -1, -1):
        b[:, k] = np.minimum(b[:, k], b[:, k + 1] - 1)
    assert np.diff(b, axis=1).min() >= 1 and b.min() >= 0 and b.max() <= 64
    return b


def amplitude_projection(y, G):
    L = np.c_[y[:, 0] - 0.45 * (G[:, 0] - 1.5), y, y[:, -1] + 0.45 * (5.5 - G[:, -1])]
    V = np.c_[np.full(len(y), 1.5), G, np.full(len(y), 5.5)]
    return weighted_profile(L, V, np.ones(len(G))) / nom
