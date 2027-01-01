from oscillator import solve
from experiment import EVENT, LIMITS, network_output, score, trained_model
import numpy as np
from functools import lru_cache

model = lru_cache()(trained_model)


def LF_and_NN(z):
    lf, coarse = solve(z, 256, 4)
    sparse = np.abs(coarse).max((1, 2))
    use = np.min(np.abs(sparse[:, None] - LIMITS), 1) <= EVENT["gate"]
    peak = lf.copy()
    ss = score(lf, "LF")
    if use.any():
        peak[use] = network_output(model(), z[use], coarse[use])
        ss[use] = score(peak[use], "NN")
    return lf, peak, ss, use


def flagged(lf, peak):
    # A discrepancy between classifiers or a predicted peak within 10% of a limit.
    return np.any(
        (np.abs(peak[:, None] / LIMITS - 1.0) <= 0.1)
        | ((lf[:, None] >= LIMITS) != (peak[:, None] >= LIMITS)),
        axis=1,
    )


def refined(z, lf, peak):
    mask = flagged(lf, peak)
    corrected = peak.copy()
    if mask.any():
        corrected[mask] = solve(z[mask], 640)
    return corrected, mask


class Solver:
    """Recorded responses are hidden from selection until queried."""

    def __init__(self, y, align):
        self._truth = y
        self.align = align
        self.ids = []
        self.nn = 0
        self.guard = 0

    def __call__(self, j):
        assert j not in self.ids
        self.ids.append(j)
        return self._truth[j]

    def local(self, z):
        lf, peak, _, use = LF_and_NN(z)
        self.nn += use.sum()
        if self.align:
            peak, ref = refined(z, lf, peak)
            self.guard += ref.sum()
        return np.log(peak[:, None] / LIMITS)
