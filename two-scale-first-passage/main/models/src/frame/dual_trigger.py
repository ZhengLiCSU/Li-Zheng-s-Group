import numpy as np
from design import D

S7 = D / "wind_law"


def stats(u, mu, A, data, level=1.0):
    x = mu + np.einsum("nfkl,nl->nfk", A, u[:, 6:])
    g = np.concatenate([x >= level, x <= -level], axis=1)
    g[:, :, 1:] = g[:, :, 1:] & (~g[:, :, :-1])
    L = data[-1]
    o = (g & (L > 0.0)).sum(2)
    s = L.sum(2)
    M = s.sum(1)
    h = np.where(M > 1e-8, o.sum(1) / np.maximum(M, 1e-8), 1.0)
    t = np.argmax(abs(x), axis=2)
    sign = np.sign(np.take_along_axis(x, t[:, :, None], axis=2)[:, :, 0])
    return dict(obs=o, exp=s, peak=abs(x).max(2), time=t, sign=sign, hit=h)
