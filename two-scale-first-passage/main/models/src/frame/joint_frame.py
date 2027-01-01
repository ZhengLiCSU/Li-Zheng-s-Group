import json
import time
from functools import lru_cache

import numpy as np
from design import D
from design import allocation
from fc_opt import nom
from fd_online import M
from fd_online import union
from input_energy import broad
from peak_shape import fitX, get_fit, make
from projection_weights import model
from proxy_response import features, jhat
from scipy.special import ndtr


@lru_cache(None)
def profile(typ):
    z, v, y = get_fit()
    if typ == 0:
        return [fitX(z, v, y, k, 0, 10, 1.0e9, 0) for k in range(2)]
    if typ == 1:
        return [fitX(z, v, y, k, 1, 1.0, 0.25, 1) for k in range(2)]
    if typ == 2:
        return [fitX(z, v, y, k, 0, 0.05, 0.25, 1) for k in range(2)]
    raise KeyError(typ)


def resolution(z, v, typ=1):
    t = v["peak"][:, ::-1]
    m = np.log(t)
    s = np.empty_like(t)
    for k, (cen, sd, b, sigma) in enumerate(profile(typ)):
        m[:, k] += (make(z, v, k, 1 if typ == 1 else 0) - cen) / sd @ b
        s[:, k] = sigma
    return m, s


def required(prob, c):
    return np.sqrt(np.maximum(prob * (1 - prob) + (prob - c) ** 2, 0.0))


def finalize(n, pilot, raw, h, lower=0.02):
    active = np.ones(n, bool)
    active[pilot] = False
    pi = np.ones(n)
    pi[active] = allocation(raw[active], h - len(pilot), lower)
    assert abs(pi.sum() - h) < 2e-8 and pi.min() > 0.0
    return pi


def environment(z, w, v, n, typ):
    m, s = resolution(z, v, typ)
    J = jhat(z, v)
    g = broad(z, v)
    md, c, beta = model(n, 0, False)
    B = (features(md, z, w, v) @ c) * nom
    return dict(m=m, s=s, j=J, g=g, b=beta, B=B)
