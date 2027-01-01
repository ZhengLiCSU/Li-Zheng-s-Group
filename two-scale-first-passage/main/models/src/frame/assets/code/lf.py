from linear import (
    D,
    Plane,
    basis,
    clock,
    fill,
    height,
    irfft,
    njit,
    np,
    peaks,
    power,
    rfft,
    wind_knots,
)


@njit(cache=True, fastmath=True)
def runmat(A, c, x):
    out = np.zeros((A.shape[2], x.shape[1]), np.complex64)
    t = np.empty(A.shape[-1], np.float32)
    for i in range(A.shape[1]):
        for j in range(A.shape[2]):
            t[:] = 0.0
            for k in range(len(c)):
                for f in range(len(t)):
                    t[f] += A[k, i, j, f] * c[k]
            for f in range(x.shape[1]):
                out[j, f] += complex(t[2 * f], t[2 * f + 1]) * x[i, f]
    return out


class LF:
    def __init__(self, tag="lf100"):
        f = np.load(D / "data" / (tag + ".npz")) if isinstance(tag, str) else tag
        self.dt = dt = float(f["dt"])
        self.n = round(dt / 0.05)
        self.ts = clock[:: self.n].copy()
        self.omega = basis[:, :: self.n].copy()
        self.size = 2 * (len(self.ts) - 1)
        self.L = f["Wout"]
        self.B = f["Wload"]
        self.points = f["points"]
