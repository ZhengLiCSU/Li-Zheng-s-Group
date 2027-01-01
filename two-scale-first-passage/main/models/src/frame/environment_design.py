from functools import lru_cache

import numpy as np


@lru_cache(None)
def read_design(path):
    f = np.load(path)
    theta = f["p"], f["m"], f["v"]
    c = f["c"]
    h = len(theta[0]) // 3
    parts = [
        (
            theta[0][j * h : (j + 1) * h] / c[j],
            theta[1][j * h : (j + 1) * h],
            theta[2][j * h : (j + 1) * h],
        )
        for j in range(3)
    ]
    for pr, u, S in parts:
        assert (
            np.isclose(pr.sum(), 1.0) and pr.min() > 0 and np.max(np.linalg.eigvalsh(S)) < 2.0
        )
    return theta, parts, c
