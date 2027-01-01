"""Tangent impulse approximation for the 45-story frame. The force knots now support both spatial laws."""

from structures import *
from scipy.fft import rfft, irfft


@njit(cache=True)
def fill(out, bias, n):
    y = np.empty((45, 401))
    for i in range(45):
        y[i, 0] = bias[i]
        for k in range(400 // n):
            y[i, (k + 1) * n] = out[i, k] + bias[i]
        if n == 2:
            y[i, 1] = (5 * y[i, 0] + 15 * y[i, 2] - 5 * y[i, 4] + y[i, 6]) / 16
            for k in range(3, 398, 2):
                y[i, k] = (9 * (y[i, k - 1] + y[i, k + 1]) - y[i, k - 3] - y[i, k + 3]) / 16
            y[i, 399] = (5 * y[i, 400] + 15 * y[i, 398] - 5 * y[i, 396] + y[i, 394]) / 16
    return y


@njit(cache=True)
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
