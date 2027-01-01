from functools import lru_cache

import numpy as np
from numba import njit
from osc_band import mid
from osc_band import nom
from osc_cells import MESH
from osc_cond import evaluate_directions
from osc_draw import sign_at
from osc_generate import response
from osc_law import threshold
from osc_polar import probcut

profile_count = 256
profile_grid_points = 1.5 + (np.arange(profile_count) + 0.5) * 4.0 / profile_count
CFG = [
    (1.0, 1.0, 1 / 3, 0),
    (0.65, 0.1, 1 / 3, 1),
    (0.85, 0.3, 0.5, 0),
    (1.35, 0.05, 1 / 3, 2),
    (0.65, 0.05, 0.5, 2),
    (1.3, 1.0, 0.4, 1),
]


def response_batch(z, G, n=256):
    return np.concatenate(
        [response(z[i : i + 512], G[i : i + 512], n) for i in range(0, len(z), 512)]
    )
