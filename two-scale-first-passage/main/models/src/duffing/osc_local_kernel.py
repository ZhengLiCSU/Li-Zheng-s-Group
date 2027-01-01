import json
from functools import lru_cache

import numpy as np
from design import draw
from osc_band import th
from osc_riskwidth import evaluate, label, load_fit
from osc_tail_design import FOLDER
from osc_tail_sampling import pscore
from scipy.special import expit


def general(s, t):
    g = np.exp(t[1])
    m = np.exp(t[2])
    a = m * (np.log(np.maximum(abs(s), 1e-30)) - t[0])
    f = np.exp(-g / m * np.logaddexp(0.0, a))
    if len(t) > 3:
        p = expit(t[4])
        r = np.exp(-g / m * np.logaddexp(0.0, a - m * t[3]))
        f += p * (r - f)
    return f


@lru_cache(None)
def trained():
    return json.loads((FOLDER / "fuller.json").read_text())


def final_scores(x, lf, m, t, wt, c):
    cls = label(x, np.log(m / lf)) + 1
    # For a given x the two kernels here have the same centre.
    fx = trained()
    s = load_fit()
    Q = np.empty((5, len(t), 3))
    for k in [1, 2, 3, 4]:
        I = cls == k
        a = t[I]
        Q[0, I] = evaluate(a, s[k][0]["coef"])
        Q[1, I] = evaluate(a, s[k][1]["coef"])
        Q[2, I] = general(a, fx[k][0]["coef"])
        Q[3, I] = general(a, fx[k][1]["coef"])
        Q[4, I] = evaluate(a, s[k][2]["coef"])
    return [np.linalg.norm(v * wt, axis=1) for v in Q] + [pscore(c, c, wt)]
