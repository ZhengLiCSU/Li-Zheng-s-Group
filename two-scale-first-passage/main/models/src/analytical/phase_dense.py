import numpy as np
from benchmark import BOUNDS
from dual_design import callback
from section_model import diff
from section_online import rr


def score(v, m):
    # Each column i contributes to exactly m cyclic phases, starting at im (mod N).
    r, n = v.shape
    starts = np.arange(n, dtype=np.int64) * m % n
    loc = (starts[None, :] + np.arange(r, dtype=np.int64)[:, None] * n).ravel()
    mass = np.bincount(loc, weights=v.ravel(), minlength=r * n).reshape(r, n)
    cs = np.cumsum(np.hstack([np.zeros((r, 1)), mass[:, -m + 1 :], mass]), axis=1)
    return (cs[:, m:] - cs[:, :-m]) / m
