import json
from functools import lru_cache

import numpy as np
from design import draw
from osc_band import th
from osc_tail_design import FOLDER
from scipy.special import expit


def label(x, d):
    # amplitude, temporal discretization sensitivity
    return (x[:, 2] > 0.8).astype(int) + 2 * (abs(d) > 0.019).astype(int)


@lru_cache(None)
def load_fit():
    return json.loads((FOLDER / "widths.json").read_text())


def evaluate(X, p):
    s, b = np.exp(p[:2])
    v = (X / s) ** 2
    r = (1 + v) ** (-b)
    if len(p) > 2:
        h, amp = np.exp(p[2:4])
        b2 = np.exp(p[4]) if len(p) > 4 else b
        r += amp * (1 + v / (h * h)) ** (-b2)
    return r / (1 + np.exp(p[3]) if len(p) > 2 else 1.0)
