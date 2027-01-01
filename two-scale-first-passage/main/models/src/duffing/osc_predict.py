from functools import lru_cache

import numpy as np
from numba import njit
from osc_band import mid
from osc_band import nom
from osc_band import th
from osc_law import forecast
from osc_law import get
from osc_law import threshold
from osc_polar import integrate
from osc_polar import polar
from osc_polar import probcut
from osc_screen import physics
from scipy.special import gammaln

ref0 = np.array([1.04, 0.88, 0.96])


def fields(a, z):
    pred0 = forecast(a, z)
    log = pred0[:, :3]
    b = np.exp(np.clip(log, -10.0, 5.0))
    return b, pred0[:, 3:]
