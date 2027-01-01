import json
from functools import lru_cache

import numpy as np
from design import D
from design import allocation
from design import draw
from design import phaseplan
from fc_opt import R
from fc_opt import nom
from scipy.special import ndtr

M = 16384
ns = (2048, 4096, 8192)
hs = (32, 64)


@lru_cache(None)
def bank():
    data = json.loads((R / "full1.json").read_text())
    return {(round(M * x["frac"]), x["alloc"], x["cal"]): x for x in data}


def stages(p, u):
    ix = draw(phaseplan(p, np.arange(len(p))), u)
    assert len(ix) == len(set(ix)) == round(p.sum())
    return ix


def union(m, s):
    x = ndtr(m / s)
    return x[:, 0] + (1.0 - x[:, 0]) * x[:, 1]


def projection(w, L, beta):
    return ((w / nom * L[:, None]) @ beta) * nom


def subset(v, sel):
    return {k: v[k][sel] for k in ["peak", "sign", "time"]}
