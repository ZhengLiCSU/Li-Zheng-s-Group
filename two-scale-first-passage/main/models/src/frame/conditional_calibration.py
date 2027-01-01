import json
import time
from functools import lru_cache
from itertools import product

import numpy as np
from design import D
from fc_opt import nom
from fd_online import M
from fd_online import union
from joint_frame import finalize, profile, required
from peak_shape import get_fit, make
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import ndtr


def train_err(k):
    z, v, y = get_fit()
    cen, sd, b, sigma = profile(1)[k]
    a = v["peak"][:, 1 - k]
    sel = (z[:, 0] >= 0) & (z[:, 0] <= 8) & (abs(z[:, 3]) <= 6) & (abs(z[:, 4]) <= 5)
    x = ((make(z, v, k, 1) - cen) / sd)[sel]
    y0 = np.log(y[sel, k] / a[sel])
    w = np.exp(-0.5 * (np.log(a[sel]) / 0.25) ** 2).clip(0.025, 1.0)
    w *= np.where(a[sel] >= v["peak"][sel, k], 1.0, 0.25)
    w /= w.mean()
    R = solve(
        x.T @ (w[:, None] * x) + np.diag([1.0e-3] + [1.0] * (x.shape[1] - 1)),
        x.T * w,
        assume_a="pos",
    )
    np.testing.assert_allclose(R @ y0, b)
    e = (y0 - x @ b) / sigma / (1.0 - np.sum(R.T * x, axis=1))
    np.testing.assert_allclose((w @ e**2) / w.sum(), 1.0)
    return e, w


def estimate(k):
    e, w = train_err(k)

    def risk(u):
        a, b, p = u
        density = (1.0 - p) * np.exp(-0.5 * (e / a) ** 2) / a + p * np.exp(
            -0.5 * (e / b) ** 2
        ) / b
        return -(w @ np.log(density + 1.0e-90)) / w.sum()

    best = min(
        [
            minimize(
                risk,
                [a, b, p],
                bounds=[(0.2, 1.0), (1.0, 5.0), (0.01, 0.8)],
                method="L-BFGS-B",
            )
            for a, b, p in product([0.55, 0.85], [1.1, 2.0], [0.10, 0.3])
        ],
        key=lambda r: r.fun,
    )
    return np.array(best.x)


@lru_cache(None)
def parameters():
    return np.column_stack([estimate(k) for k in [0, 1]])


def event(shift, scale, a, b, p):
    t = shift / scale
    cond = ndtr(t / a) * (1.0 - p) + ndtr(t / b) * p
    return cond[:, 0] + (1.0 - cond[:, 0]) * cond[:, 1]


def select_h(state, h, aux=None):
    m = state["mean"]
    s = state["scale"]
    norm = state["norm"]
    n = state["n"]
    c = union(m, 0.7 * s)
    choices = [
        union(m, s),
        event(m, s, *parameters()),
        event(m, s, 0.90, 1.8, 0.03),
        union(m, 1.15 * s),
        event(m, s, 0.75, 1.25, 0.33),
        union(m, 0.85 * s),
    ]
    if aux is not None:
        choices = [choices[k] for k in aux]
    for p in choices:
        pi = finalize(n, state["pilot"], norm * required(p, c), h)
        yield c, pi
