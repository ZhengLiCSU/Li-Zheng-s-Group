from functools import lru_cache
from math import asinh, floor

import numpy as np
from numba import njit
from osc_band import mid
from osc_band import nom
from osc_band import th
from osc_cond import compactmap
from osc_cond import evaluate_directions
from osc_law import threshold
from osc_measure import angular_ratio
from osc_polar import polar
from osc_polar import probcut
from osc_screen import physics

MESH = 512
NG = 24
NB = 144
DX = 4.0 / MESH
CEN = 1.5 + DX * (np.arange(MESH) + 0.5)


@njit(cache=True, inline="always")
def interpolate_cells(y, g, u):
    n = len(g)
    if u < g[0]:
        return y[0] + 0.45 * (u - g[0]), NG - 1
    if u >= g[-1]:
        return y[-1] + 0.45 * (u - g[-1]), NG - 1
    low = 0
    high = n - 1
    while low + 1 < high:
        med = (low + high) // 2
        if u >= g[med]:
            low = med
        else:
            high = med
    s = (u - g[low]) / (g[low + 1] - g[low])
    a = y[low]
    b = y[low + 1]
    dz = b - a
    left = dz if low == 0 else (a - y[low - 1]) * (g[low + 1] - g[low]) / (g[low] - g[low - 1])
    right = (
        dz
        if low + 2 >= n or g[low + 2] == g[low + 1]
        else (y[low + 2] - b) * (g[low + 1] - g[low]) / (g[low + 2] - g[low + 1])
    )
    rough = max(abs(left - dz), abs(right - dz))
    r = 0
    if rough > 0.009:
        r = 1
    if rough > 0.027:
        r = 2
    if rough > 0.075:
        r = 3
    if rough > 0.16:
        r = 4
    if rough > 0.32:
        r = 5
    r += 6 * (s > 0.16 and s < 0.84)
    r += 12 * (abs(dz) > 0.065)
    return a + dz * s, r


@njit(cache=True, inline="always")
def identify(y, g, u):
    e, t = interpolate_cells(y, g, u)
    a = e + mid[0] - threshold[0]
    b = e + mid[1] - threshold[1]
    c = e + mid[2] - threshold[2]
    v = a
    k = 0
    if abs(v) > abs(b):
        v = b
        k = 1
    if abs(v) > abs(c):
        v = c
        k = 2
    band = min(NB - 1, max(0, int(floor(0.5 * NB + 10.0 * asinh(v / 0.004)))))
    return k, band, t
