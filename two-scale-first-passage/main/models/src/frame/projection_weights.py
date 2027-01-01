import json
from functools import lru_cache

import numpy as np
from fd_online import bank
from project_loads import W2


@lru_cache(None)
def params(n):
    return json.loads((W2 / f"params{n}.json").read_text())


def model(n, b, retrain):
    coef = np.array(params(n)["choices"][b]["coef"] if retrain else params(n)["common"])
    return bank()[n, 1, 4]["model"], coef[3:], coef[:3]
