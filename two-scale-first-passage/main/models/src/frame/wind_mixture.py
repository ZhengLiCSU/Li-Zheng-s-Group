import time

import numpy as np
from coupled_fit import screening
from design import D
from environment_design import read_design
from fc_opt import nom
from fd_online import M
from is_reference import MEANS
from marginal import ratio
from scipy.special import ndtr

wind_basis = D / "wind_basis"


def mixture():
    return read_design(D / "outer_law.npz")[0]


def outer_scale(z, w, v):
    g = ratio(z, mixture())
    R = g * w[:, 0] * np.exp(-MEANS[0] * (z[:, 0] - 0.5 * MEANS[0]))
    return R * v["hit"]
