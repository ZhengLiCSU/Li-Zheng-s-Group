import numpy as np
from design import draw
from osc_band import th
from osc_tail_sampling import selected


def execute(state, h, arm, wt, u, read):
    J, obs, c, scores, mark, mask = state
    prob, scheme = selected(h, mask, scores[arm])
    remainder = np.setdiff1d(draw(scheme, u), J)
    ids = np.r_[J, remainder]
    assert len(ids) == h and len(set(ids)) == h
    top = np.r_[obs, [read(int(i)) for i in remainder]]
    v = wt[ids] / prob[ids]
    event = top[:, None] >= th
    est = (wt @ c + v @ (event - c[ids])) / len(wt)
    return est, ids, prob, scheme
