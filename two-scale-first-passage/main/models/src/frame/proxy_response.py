import json
from functools import lru_cache

import numpy as np
from fd_online import bank
from numba import njit
from project_loads import W2, guard, xvar
from wind_width import cell
from wind_width import whiten


@njit(cache=True)
def rt(x, trees, init):
    out = np.empty(len(x))
    for i in range(len(x)):
        v = init
        for k in range(trees.shape[0]):
            r = 0
            while trees[k, r, 4] == 0.0:
                cut = trees[k, r, 1]
                r = int(trees[k, r, 2] if x[i, int(trees[k, r, 0])] <= cut else trees[k, r, 3])
            v += trees[k, r, 5]
        out[i] = v
    return out


@lru_cache(None)
def load_model(index):
    with np.load(W2 / f"forest{index}.npz") as f:
        return f["forest"], float(f["base"])


def jhat(z, v, index=2):
    x = xvar(z, v, 2)
    a, m = guard(v)
    U = rt(x, *load_model(index))
    return a.astype(float) - m * U.clip(0.0, 1.0)


def features(model, z, w, v):
    wids = model["widths"]
    basis = model["basis"]
    kernel = [[wids[h] for h in row] for row in model["kernel"]]
    o, t, u = whiten(z, w, v["hit"])
    out = []
    for i in range(12):
        r = (o[:, i : i + 1], t[:, i : i + 1], u[:, i : i + 1, :])
        for width, offset in kernel[i % len(kernel)]:
            out.append(cell(*r, width, offset, basis)[:, 0, :])
    return np.column_stack(out)
