from functools import lru_cache

import numpy as np
from numba import njit
from osc_band import X
from osc_band import mid
from osc_band import nom
from osc_cells import MESH
from osc_draw import sign_at
from osc_generate import KNOTS
from osc_law import threshold
from osc_polar import probcut

profile_grid = X / "profile_grid"


def allocation_options():
    return [
        (k, s, g)
        for k in (24, 28, 32, 36, 40, 44, 48)
        for s in (0.25, 0.45, 0.7)
        for g in (0.1, 0.35)
    ]


@njit(cache=True)
def onemesh(centers, k, sigma, guard):
    # Infill about predicted excursion locations, with two endpoints and capped density.
    output = np.empty((len(centers), k), dtype=np.int64)
    w = np.empty(63)
    for i in range(len(centers)):
        total = 0.0
        for j in range(63):
            t = KNOTS[j + 1]
            ww = 0.0
            for l in range(3):
                d = (t - centers[i, l]) / sigma
                ww += np.exp(-0.5 * d * d)
            w[j] = ww
            total += ww
        for j in range(63):
            w[j] = guard + (1.0 - guard) * 63.0 * w[j] / max(1.0e-30, total)
        a = (k - 2.0) / 63.0
        for z in range(30):
            sq = 0.0
            h = 0
            for j in range(63):
                if a * w[j] >= 1.0:
                    h += 1
                else:
                    sq += w[j]
            b = (k - 2.0 - h) / sq
            if abs(a - b) < 1.0e-12:
                break
            a = b
        at = 0.501
        cs = 0.0
        p = 1
        output[i, 0] = 0
        for j in range(63):
            cs += min(1.0, a * w[j])
            if cs > at:
                output[i, p] = j + 1
                at += 1.0
                p += 1
        assert p == k - 1
        output[i, p] = 64
    return output
