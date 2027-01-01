import json
import time
from functools import lru_cache

import numpy as np
from design import D
from dual_trigger import S7
from fc_opt import nom
from fd_online import M
from fd_online import union
from joint_frame import environment


def load_spectrum(setting):
    rows, steps = [None, (24576, 70), (16384, 55)][setting]
    return json.loads((S7 / "spectrum" / f"model_{setting}_{rows}_{steps}.json").read_text())


@lru_cache(None)
def keys(setting):
    return {r["fam"]: r for r in load_spectrum(setting)}


def screening(z, w, v, upper, n):
    d = environment(z, w, v, n, 1)
    # Only use an upward correction for a competing mode above the lower-storey margin.
    # The numerical transfer is accurate within the indicated physical range.
    a = np.log(np.maximum(upper["peak"].max(1), 1.0e-12))
    ok = (z[:, 0] >= 0.0) & (z[:, 0] <= 8.0) & (abs(z[:, 3]) <= 6.0) & (abs(z[:, 4]) <= 5.0)
    a = np.where(ok, a, -100.0)
    valid = a > d["m"][:, 0]
    m = d["m"].copy()
    s = d["s"].copy()
    m[valid, 0] = a[valid]
    s[valid, 0] = 0.00065
    c = union(m, 0.8 * s)
    d.update(m=m, s=s, S=c)
    return d
