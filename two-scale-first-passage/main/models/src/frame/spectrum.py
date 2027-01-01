import numpy as np


def expanded(p, family):
    # same-width double-centre and free two-width families have two kernels per environmental component
    if family == 0:
        return p.reshape(12, 1, 2)
    if family == 1:
        a = p.reshape(12, 3)
        return np.stack([np.stack([a[:, 0], a[:, 1]], 1), np.stack([a[:, 0], a[:, 2]], 1)], 1)
    if family == 2:
        return p.reshape(12, 2, 2)
    if family == 3:
        a = p.reshape(12, 3)
        return np.stack([np.stack([a[:, 0], a[:, 2]], 1), np.stack([a[:, 1], a[:, 2]], 1)], 1)
    if family == 4:
        return p.reshape(12, 1, 2)
    raise KeyError(family)
