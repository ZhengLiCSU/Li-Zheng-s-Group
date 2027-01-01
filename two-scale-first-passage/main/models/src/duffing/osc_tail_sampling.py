from functools import lru_cache

import numpy as np
from design import allocation
from design import draw
from design import phaseplan
from osc_band import th
from scipy.special import expit
from scipy.special import stdtr


def pscore(c, p, w):
    return np.linalg.norm(w * np.sqrt(np.maximum(0.0, p * (1.0 - p) + (p - c) ** 2)), axis=1)


def cdf_h(y, f):
    u = y / f["scale"]
    p = stdtr(f["dof"], u)
    if f["mixture"] > 0.0:
        a = stdtr(f["dof"], u / f["outer_ratio"])
        p += f["mixture"] * (a - p)
    return p


def selected(H, mask, score, eps=0.03):
    p = np.ones(len(mask))
    p[mask] = allocation(score[mask], H - (~mask).sum(), eps)
    plan = phaseplan(p, np.arange(len(p)))
    return p, plan
