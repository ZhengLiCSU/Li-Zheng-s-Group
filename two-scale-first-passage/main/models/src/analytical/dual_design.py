import numpy as np
from benchmark import BOUNDS
from benchmark import peak
from section_model import TGT, cover, phi
from section_model import diff
from section_online import rr

WORK = TGT / "profiles"


def callback(p):
    return np.concatenate([peak(p[j : j + 128]) for j in range(0, len(p), 128)])


def priority(v, w, x, t, s, u, k, mode):
    if mode == "uniform":
        return np.full_like(v, 1.0 / v.shape[1])
    rho = cover(x, k)
    if mode == "risk":
        r = np.where(rho == 1.0, 1.0, 2 * phi(v) * t)
    elif mode == "slope":
        r = np.where(rho == 1.0, 1.0, 2 * phi(v) * np.sqrt(t * (t + 0.002 * np.abs(u))))
    elif mode == "mixed":
        r = np.where(rho == 1.0, 1.0, 2 * phi(v) * (0.0005 * s + 0.002 * np.abs(u)))
    else:
        raise ValueError(mode)
    p = w * r
    return 0.2 / p.shape[1] + 0.8 * p / p.sum(1, keepdims=True)
