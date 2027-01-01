import numpy as np
from screen import gaussian_parameters

ORDER = [0, 1] + list(range(3, 19)) + [2]


def condparam():
    m, h, p, _, _ = gaussian_parameters()
    c = h @ h.transpose(0, 2, 1)
    c = np.r_[c, np.eye(19)[None]]
    m = np.r_[m, np.zeros((1, 19))]
    c = c[:, ORDER][:, :, ORDER]
    m = m[:, ORDER]
    chi = np.linalg.inv(c[:, :-1, :-1])
    dirs = (chi @ c[:, :-1, -1:])[:, :, 0]
    sd = np.sqrt(c[:, -1, -1] - np.sum(dirs * c[:, :-1, -1], 1))
    r = np.log(np.r_[p, 0.1]) - 0.5 * np.linalg.slogdet(c[:, :-1, :-1])[1]
    return m, chi, dirs, sd, r
