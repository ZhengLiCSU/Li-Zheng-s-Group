import numpy as np


def moments(phase, e, pi, detail=False):
    """Exact mean/variance over one independent uniform phase, conditional on the ordering."""
    full, j, edge = phase
    h = int(edge[-1])
    if not h:
        return np.zeros(e.shape[1])
    q = e[j] / pi[j, None]
    first = np.searchsorted(edge, np.arange(h), side="right") - 1
    delta = np.diff(q, axis=0)
    turns = edge[1:-1] % 1
    active = np.flatnonzero((turns > 0) & np.any(delta != 0, axis=1))
    rank = active[np.argsort(turns[active])]
    lengths = np.diff(np.r_[0.0, turns[rank], 1.0])
    vals = np.cumsum(np.vstack([q[first].sum(0) - e[j].sum(0), delta[rank]]), axis=0)
    variance = lengths @ (vals**2)
    if detail:
        return variance, lengths, vals
    return variance
