from run import L, Net, np
from lf import LF, fill, height, irfft, power, rfft, runmat, wind_knots
from numba import njit

F = L / "verification"
ss = np.arange(-7.0, 7.1, 1.0)
dd = np.arange(-6.0, 6.1, 2.0)


@njit(cache=True)
def local_weights(arr, s):
    k = min(max(int((s - arr[0]) / (arr[1] - arr[0])) - 1, 0), len(arr) - 4)
    w = np.ones(4, np.float32)
    for i in range(4):
        for j in range(4):
            if i != j:
                w[i] *= (s - arr[k + j]) / (arr[k + i] - arr[k + j])
    return k, w


@njit(cache=True)
def local(A, bias, s, d, ss, dd):
    i, u = local_weights(ss, s)
    j, v = local_weights(dd, d)
    a = A[i : i + 4, j : j + 4].copy()
    w = (u[:, None] * v[None, :]).reshape(16)
    b = np.zeros(45)
    for k in range(16):
        b += w[k] * bias[i + k // 4, j + k % 4]
    return a.reshape((16, a.shape[2], a.shape[3], a.shape[4])), w, b


class Fine(LF):
    def __init__(self, tag=100):
        super().__init__("lf" + str(tag))
        a = np.load(F / f"array{tag}.npz")
        self.A = rfft(np.ascontiguousarray(a["G"], np.float32), self.size).view(np.float32)
        self.bias = a["bias"]

    def simulate(self, z):
        table, coef, b = local(self.A, self.bias, z[3], z[4], ss, dd)
        v = wind_knots(z, self.ts, z[6:] @ self.omega, self.points, power, height)
        if self.n == 2:
            v[:, 0] += 0.25 * (1.5 * v[:, 0] - 0.5 * v[:, 1])
        x = rfft((self.B @ v).astype(np.float32), self.size)
        y = irfft(runmat(table, coef, x), self.size)
        return fill(self.L @ y, b, self.n)


class FineNet(Net):
    def __init__(self, tag=100):
        self.lf = Fine(tag)
        self.w = {
            k: v.astype(np.float32) for k, v in np.load(F / f"localnet{tag}.npz").items()
        }
