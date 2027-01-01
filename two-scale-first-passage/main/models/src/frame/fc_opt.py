import numpy as np
from design import D
from numba import njit

R = D / "crossing_width"
nom = np.array([0.00245, 0.00043, 3.1e-05])


def covars(z, w, peak, m, s, nfeat):
    d = np.log(peak.max(1))
    mass = np.log(np.maximum(np.linalg.norm(w / nom, axis=1) / 1.8, 1.0e-9)).clip(-5.0, 5.0)
    a = np.log(np.maximum(s / 0.17, 1.0e-7)).clip(-5, 4) * 0.5
    count = np.log(np.maximum(m, 1.0)).clip(0, 2)
    drift = 1.0 * (peak.argmax(1) == 1)
    k = np.abs(np.log(peak[:, 0] / peak[:, 1]))
    x = np.column_stack(
        [
            d * 1.0e3,
            mass,
            a,
            count,
            drift,
            z[:, 0] - 4.0,
            np.log(np.clip(k, 0.005, 0.99) / 0.25) * 0.5,
        ]
    )
    return np.ascontiguousarray(x[:, :nfeat])


def protect(z, w, peak):
    return (
        (z[:, 0] < 0.0)
        | (z[:, 0] > 7.0)
        | (np.abs(z[:, 3]) > 6.0)
        | (np.abs(z[:, 4]) > 6.0)
        | ((peak.max(1) < 1.0) & (peak[:, 1] > 0.63))
    )
