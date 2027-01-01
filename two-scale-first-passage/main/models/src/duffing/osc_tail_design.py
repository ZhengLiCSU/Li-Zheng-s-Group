import json
from functools import lru_cache

import numpy as np
from osc_band import W
from osc_band import th

FOLDER = W / "posterior"


def features_h(x, g, med, h):
    shift = 0.5 * g / ((640 / 256) ** 4 - 1.0) - 0.00006
    sigma = 0.000052 + 0.004 * abs(g)
    # the physical distance of the 640-grid peak to the closest nominal level is excluded
    g1 = (g / 0.018).clip(-2.0, 2.0)
    g2 = abs(g1) - 0.5
    d0 = g1**2
    A = x[:, 4] - 0.7
    B = x[:, 3] * 0.50
    u = np.log(med / 4.0)
    g3 = np.minimum(abs(g1), 0.10) / 0.10 - 0.5
    amp = x[:, 2] * 0.5
    Z = np.column_stack(
        (
            np.ones(len(g)),
            g1,
            g2,
            d0,
            A,
            B,
            amp,
            x[:, 5] / 3,
            x[:, 6] / 3,
            u * 4,
            g3,
            u * g1 * 4,
            g2 * B,
            A * B,
            amp * g1,
            amp * u * 4,
        )
    )
    return Z, shift, sigma


@lru_cache(None)
def tailfit():
    m = json.loads((FOLDER / "tails.json").read_text())
    return np.array(m["b"]), np.array(m["g"]), m["single"], m["two"]
