import numpy as np
from osc_band import th
from osc_fast import solve
from osc_screen import physics


def exact_peaks(z, steps=5120):
    y = solve(z, steps, 128)
    # Check values close enough to the threshold to matter to an indicator.
    near = np.flatnonzero(np.min(abs(y[:, None] - th), 1) < 1.0e-7)
    if len(near):
        y[near] = physics().solve(z[near], steps)
    assert np.isfinite(y).all() and min(y) > 0.0
    return y
