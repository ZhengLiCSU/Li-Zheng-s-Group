from oscillator import solve as solve
import json, numpy as np
from pathlib import Path
from functools import lru_cache

events = json.loads(Path("parameters/events.json").read_text())
levels = np.array(events["thresholds"])


@lru_cache
def gaussian_parameters():
    f = json.loads(Path("parameters/sampling.json").read_text())
    leaves = f["components"]
    assert all(x["kind"] == "gaussian" and x["defensive_epsilon"] == 0.1 for x in leaves)
    weights = np.array(f["weights"])
    weights = weights / weights.sum()
    mu = np.concatenate([x["means"] for x in leaves])
    C = np.linalg.cholesky(np.concatenate([x["covariances"] for x in leaves]))
    pi = 0.9 * np.concatenate(
        [w * np.array(x["mixture_weights"]) for w, x in zip(weights, leaves)]
    )
    assert abs(pi.sum() - 0.9) < 1.0e-12
    return (
        mu,
        C,
        pi,
        np.linalg.inv(C),
        np.log(pi) - np.log(np.diagonal(C, axis1=1, axis2=2)).sum(1),
    )
