import json
from functools import lru_cache

import numpy as np
from fc_opt import R
from fd_online import bank

W2 = R / "projection"


def guard(v):
    k = v["peak"].max(1) >= 1.0
    raw = v["obs"].sum(1)
    return k, raw


def xvar(z, v, kind):
    a = v["peak"]
    t = v["time"]
    g = v["sign"]
    x = v["obs"]
    s = v["exp"]
    h = (a[:, 0] < a[:, 1]).astype(int)
    i = np.arange(len(h))
    U = np.log(s.sum(1).clip(1e-9))
    m = x.sum(1)
    X = np.column_stack(
        [U, m, a[i, h], a[:, 1] / a[:, 0].clip(1e-8), z[:, 0], t[i, h] / 400.0, g[i, h]]
    )
    if kind == 0:
        return X[:, :3]
    if kind > 1:
        X = np.c_[X, z[:, 1:6], x, np.log(s.clip(1e-9)), t / 400.0, g]
    if kind > 2:
        X = np.c_[X, z[:, 6:]]
    return X
