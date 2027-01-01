from functools import lru_cache

import numpy as np
from generate import D
from numba import njit
from run import save
from scipy.fft import irfft, rfft
from wind import basis, height, power
from wind import j as story
from wind import t as clock

L = D / "upper_filters"
G = np.arange(0.0, 8.0001, 0.025)


def factors():
    with np.load(L / "kernel.npz") as kernel:
        return kernel["Q"], kernel["H"], kernel["b"]


def loads():
    U = power[None, :] * np.exp(0.12 * G[:, None])
    coh = np.exp(-0.12 * (162 - height) / np.maximum(U, 1.0))
    base = 0.5 * 1.225 * 24 * 3.6 * U**2
    A = 0.18 * 0.18 * base * coh
    a = 0.18 * 0.18 * base * (1.0 - coh)
    b = 0.15 * base
    # four combinations of intensity, lift amplitude and phase sin/cos
    f = 0.30 * 2 * np.pi * clock[1:] + 0.03 * story[:, None]
    p = 2 * np.pi * 0.12 / 24 * U[:, :, None] * clock[1:] + 0.015 * story[:, None]
    F = np.stack(
        [
            a[:, :, None] * np.sin(f),
            a[:, :, None] * np.cos(f),
            b[:, :, None] * np.sin(p),
            b[:, :, None] * np.cos(p),
        ],
        axis=1,
    )
    return A, F


def prepare():
    Q, H, b = factors()
    A, F = loads()
    B = rfft(basis[:, 1:], 800)
    Y = rfft(H, 800)
    U, d, E = np.linalg.svd(A, full_matrices=False)
    e = np.count_nonzero(d > d[0] * 1e-8)
    P = U[:, :e] * d[:e]
    print("rank of turbulence coefficients", e, flush=True)
    Z = np.einsum("jk,abkt->jabt", E[:e], Y)
    lin = irfft(Z[:, :, :, None, :] * B, 800)[..., :400].swapaxes(-1, -2).copy()
    det = np.empty((len(G), 4, len(H), 2, 400))
    for i in range(0, len(G), 8):
        sl = slice(i, i + 8)
        T = rfft(F[sl], 800)
        det[sl] = irfft(np.einsum("ijft,abft->ijabt", T, Y), 800)[..., :400]
    print(lin.shape, det.shape, flush=True)
    save(L / "operators.npz", Q=Q, b=b, P=P, lin=lin, det=det)


@njit(cache=True)
def weight(x, x0, dx, N, k):
    a = max(0.0, min(N - 1.0, (x - x0) / dx))
    i = max(0, min(int(a) - k // 2 + 1, N - k))
    w = np.ones(k)
    for j in range(k):
        for l in range(k):
            if j != l:
                w[j] *= (a - i - l) / (j - l)
    return i, w


@njit(cache=True, fastmath=True)
def coeffs(z, Q, b, P, det):
    n = len(z)
    nq = Q.shape[2]
    np1 = P.shape[1]
    out = np.zeros((n, np1 * nq))
    means = np.empty((n, 2, 400))
    for m in range(n):
        i, u = weight(z[m, 3], -6.0, 0.5, Q.shape[0], 6)
        j, v = weight(z[m, 4], -5.0, 1.0, Q.shape[1], 6)
        k, w = weight(z[m, 0], 0.0, 0.025, det.shape[0], 4)
        modes = np.zeros(nq)
        bias = np.zeros(2)
        for f in range(len(u)):
            for g in range(len(v)):
                c = u[f] * v[g]
                for l in range(nq):
                    modes[l] += c * Q[i + f, j + g, l]
                for l in range(2):
                    bias[l] += c * b[i + f, j + g, l]
        phi = 2 * np.pi * (0.5 + 0.16 * np.tanh(z[m, 5]))
        I = min(0.45 / 0.18, max(0.05 / 0.18, np.exp(0.1 * z[m, 1])))
        V = min(0.45 / 0.15, max(0.03 / 0.15, np.exp(0.15 * z[m, 2])))
        uv = np.array([I * np.cos(phi), I * np.sin(phi), V * np.cos(phi), V * np.sin(phi)])
        for j1 in range(np1):
            sw = 0.0
            for g in range(len(w)):
                sw += w[g] * P[k + g, j1]
            for l in range(nq):
                out[m, j1 * nq + l] = sw * I * modes[l]
        for l in range(2):
            means[m, l, :] = bias[l]
        for a in range(len(w)):
            for h in range(4):
                for l in range(nq):
                    c = w[a] * uv[h] * modes[l]
                    for f in range(2):
                        for j1 in range(400):
                            means[m, f, j1] += c * det[k + a, h, l, f, j1]
    return means, out


@lru_cache(None)
def arrays():
    a = np.load(L / "operators.npz")
    return a["Q"], a["b"], a["P"], a["det"], a["lin"].reshape(-1, 25600)


def matrices(z):
    q, b, p, d, l = arrays()
    mu, c = coeffs(z, q, b, p, d)
    return mu, (c @ l).reshape(len(z), 2, 400, 32)
