from functools import lru_cache

import numpy as np
from numba import njit
from osc_band import mid
from osc_band import nom
from osc_band import th
from osc_cond import compactmap
from osc_cond import evaluate_directions
from osc_law import threshold
from osc_polar import polar
from osc_polar import probcut
from osc_screen import physics


def pay(c, n):
    p = np.maximum(1.0e-14, c).copy()
    assert n <= len(p) + 1.0e-5 and n > 0.0
    if abs(n - len(p)) < 1.0e-8:
        return np.ones_like(p)
    t = n / p.sum()
    for iteration in range(35):
        heavy = t * p >= 1.0
        z = (n - heavy.sum()) / p[~heavy].sum()
        if abs(z - t) < 1.0e-12 * max(1.0, abs(t)):
            break
        t = z
    b = np.minimum(1.0, t * p)
    assert abs(b.sum() - n) < 1.0e-6
    return b


def safe(x, guard=0.035):
    return guard + (1.0 - guard) * x / np.mean(x)
