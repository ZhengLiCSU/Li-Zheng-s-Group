import numpy as np
from osc_band import features
from osc_band import nom


def get_fields(z, w, lf, nn, A):
    d, p, k = features(lf)
    amp = 0.45 * z[:, 2] + np.log(np.linalg.norm(z[:, 3:], axis=1) / 4)
    v = np.arcsinh(np.log(nn / lf) / 0.01)
    h = (amp - np.array([1.20, 1.65, 1.92])[k] + 0.012 * d) / 0.16
    base = np.array([8.0, 15.0, 22.0])[k]
    x = np.stack(
        [
            d,
            np.log(np.maximum(w / nom[k], 1.0e-19) / base),
            np.clip(h, -3.0, 3.0),
            np.clip(v, -3.0, 3.0),
            A,
            z[:, 0],
            z[:, 1],
        ],
        1,
    )
    return x, k, p
