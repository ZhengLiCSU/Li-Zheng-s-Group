import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

X = Path(__file__).resolve().parent
DDD = X / "examples/Duffing/Duffing"
th = np.array(json.loads((DDD / "parameters/events.json").read_text())["thresholds"])
nom = np.array([0.001, 0.0001, 1e-05])
W = X / "oscillator/bandwidth"
mid = np.array([0.006, 0.009, 0.012])
width = np.array([0.006, 0.008, 0.009])


def features(lf):
    a = np.log(lf[:, None] / th) + mid
    t = a / width
    p = 0.96 * ndtr(t) + 0.04 * ndtr(t * 0.25)
    k = np.abs(t).argmin(1)
    d = t[np.arange(len(t)), k]
    return d, p, k
