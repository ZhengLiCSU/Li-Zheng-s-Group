import numpy as np
from design import D
from design import allocation
from fc_opt import covars, protect
from probability_floor import rawscore

folder = D / "price_laws"


def covariates(z, w, v, m, s, G, mode=1):
    u = covars(z, w, v["peak"], v["obs"].sum(1), v["exp"].sum(1), 7)
    if mode > 0:
        # Dimensionless standardized distance. A width of 0.1 corresponds to one calibrated standard deviation.
        u[:, 0] = 0.1 * (m / s).max(1)
        u[:, 2] = np.log(np.maximum(0.0002, np.sqrt(G)) / 0.09).clip(-5.0, 3.0)
        if mode == 2:
            u[:, 2] = np.log(np.maximum(0.0002, np.sqrt(G)) / 0.09)
    return u


def apply(n, z, w, v, env, law):
    X = covariates(z, w, v, env["m"], env["s"], env["g"], law["mode"])
    keep = protect(z, w, v["peak"])
    if keep.sum() >= n:
        keep[:] = False
    p = np.ones(len(X))
    score = rawscore(X[~keep], law)
    p[~keep] = allocation(score, n - keep.sum(), np.exp(law["a"][-1]))
    return p
