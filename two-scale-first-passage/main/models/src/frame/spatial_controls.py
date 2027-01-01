import time

import numpy as np
from coupled_fit import screening
from design import D
from fc_opt import nom
from fd_online import M
from system_deploy import one_matrix, spatial_basis
from transfer import matrices
from wind_mixture import mixture
from wind_mixture import outer_scale

wind_fit = D / "wind_fit"
DB = 267
G = 384


def field_columns(z, mods):
    # Each bounded hidden function has an elementary mean under every component of g.
    p, m, c = mixture()
    res = []
    means = []
    outs = []
    const = []
    for model in mods:
        w = model["W"]
        b = model["b"]
        x = z[:, :6] @ w + b
        u = m @ w + b
        v = np.einsum("bid,id->bd", c @ w, w)
        if str(model["activation"]) == "cos":
            F = np.cos(x)
            Q = np.cos(u) * np.exp(-0.5 * v)
        elif str(model["activation"]) == "gauss":
            F = np.exp(-0.5 * x * x)
            Q = np.exp(-0.5 * u * u / (1.0 + v)) / np.sqrt(1.0 + v)
        else:
            raise KeyError("field")
        mu = p @ Q
        y = F @ model["A"] + model["a"]
        r = mu @ model["A"] + model["a"]
        # Sorting involves previously fitted output weights only.
        order = np.argsort(-np.sum(model["A"] ** 2, axis=1), kind="stable")
        outs.append(y)
        const.append(r)
        res.append(F[:, order])
        means.append(mu[order])
    arr = np.stack(res, axis=2).reshape(len(z), -1)
    avg = np.stack(means, axis=1).ravel()
    return np.column_stack([np.ones(len(z))] + outs + [arr]), np.concatenate(
        [np.ones(1)] + const + [avg]
    )


def control_columns(z, w, v, traces, models, R=16, common=False):
    B = spatial_basis(one_matrix(z, w, v), 2, 1)
    assert B.shape[1] == DB - 3
    if common:
        return B
    F, E = field_columns(z, models)
    base = outer_scale(z, w, v)
    coarse = base[:, None] * F[:, :G] - E[:G]
    count = v["obs"].sum(1)
    raw = count * (traces[:, 0] - traces[:, 1 : R + 1].mean(1))
    # The factor multiplying the signed difference is deterministic for a given
    # environment after cancelling the full joint likelihood.
    W = w / nom
    H = W * raw[:, None]
    local = np.c_[
        H,
        np.linalg.norm(H, axis=1)[:, None]
        * np.sign(raw[:, None])
        * F[:, 1 : G - 2]
        / np.sqrt(3.0),
    ]
    X = np.c_[B, coarse, local]
    assert X.shape[1] == DB - 3 + 2 * G and np.isfinite(X).all()
    return X
