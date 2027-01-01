import time

import numpy as np
from coupled_fit import screening
from design import D
from fc_opt import nom
from fd_online import M
from transfer import matrices
from wind_mixture import mixture
from wind_mixture import wind_basis

fields = ["cos_192_120_16", "gauss_192_145_16"]


def modelset(count):
    return [dict(np.load(wind_basis / (f + ".npz"))) for f in fields[:count]]
