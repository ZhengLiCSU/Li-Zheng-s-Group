import json
from functools import lru_cache

import numpy as np
from fd_online import bank
from project_loads import xvar
from proxy_response import load_model, rt


def broad(z, v):
    m = v["obs"].sum(1)
    return np.exp(rt(xvar(z, v, 2), *load_model(5))) * m**2
