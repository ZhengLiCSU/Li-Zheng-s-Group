import numpy as np
from benchmark import BOUNDS
from section_model import diff


def rr(*a):
    return np.random.default_rng(list(map(int, a)))
