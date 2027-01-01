import time
from functools import lru_cache

import numpy as np
from adapt import glm
from coupled_fit import keys
from coupled_fit import screening
from design import D
from design import outside as guardHF
from design import scales
from fc_opt import nom
from fd_online import M
from fd_online import union
from projection_weights import model
from spectrum import expanded
from wind_width import whiten


@lru_cache(None)
def vf(setting, fam):
    if fam == 8:
        return model(4096, 0, False)[0]
    return keys(setting)[fam]


def one_matrix(z, w, v):
    return whiten(z, w, v["hit"])


def spatial_basis(base, setting, fam):
    X, T, B = base
    W = np.concatenate([np.ones((len(X), 12, 1)), B], 2)
    if setting == 2:
        W = np.concatenate([W, (B * B - 1.0) / 2.0**0.5], 2)
    law = vf(setting, fam)
    arg = expanded(np.array(law["P"]), fam)
    w = np.exp(arg[None, :, :, 0])
    q = (T[:, :, None] - arg[None, :, :, 1]) / w
    g = (X[:, :, None] / w) * np.exp(-0.5 * q * q)
    raw = g[:, :, :, None] * W[:, :, None, :]
    raw[:, :, :, 0] -= 1.0
    if fam == 4:
        V = (g * q)[:, :, :, None] * W[:, :, None, :]
        raw = np.concatenate([raw, V], 2)
    return raw.reshape(len(X), -1)


def posterior7(z, w, v, F, m, s, read, h=32, refine=True):
    a = F[:, :, 0]
    ml = np.log(a)
    sl = scales(z)
    ok = (z[:, 0] >= 0) & (z[:, 0] <= 8) & (abs(z[:, 3]) <= 6) & (abs(z[:, 4]) <= 5)
    valid = (abs(m - ml) < np.maximum(5 * sl, 0.012)) & ok[:, None]
    # The activated channel has to agree with the storey controlling the LF + NN record.
    upper_active = s[:, 0] == 0.00065
    matches_up = np.isin(F[:, 0, 1], [28, 29]) & upper_active
    matches_low = (F[:, 0, 1] == 4) & (~upper_active)
    valid[:, 0] &= matches_up | matches_low
    mt = np.where(valid, m, ml)
    st = np.where(valid, s, sl)
    norm = np.linalg.norm(w / nom, axis=1)
    pre = guardHF(z, h)
    p = union(mt, st)
    q = union(ml, sl)
    r = norm * np.sqrt(np.maximum(0, p * (1.0 - p) + 0.03 * (p - q) ** 2))
    r[pre] = -1.0
    add = np.argsort(-r, kind="stable")[: max(0, min(6, h - 1) - len(pre))]
    idx = np.r_[pre, add].astype(int)
    obs = np.log(np.array([read(int(i)) for i in idx])).reshape(-1, 2)
    mu, sd = glm(mt, st, add, obs[len(pre) :], nu=14.0 if refine else 8.0)
    return dict(
        mean=mu, scale=sd, pilot=idx, tail=~valid, obs=obs, z=z, v=v, norm=norm, n=len(w)
    )
