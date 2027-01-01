"""Gravity-tangent linear filters for selected components. Only used to screen, allocate and form controls."""

from structures import *
from scipy.fft import rfft, irfft
from functools import lru_cache
import sys, time

D0 = Path(__file__).resolve().parent
OD = D0 / "operators"
OD.mkdir(parents=True, exist_ok=True)
S = np.arange(-6.0, 6.1, 0.5)
R = np.arange(-5.0, 5.1, 1.0)
G = np.arange(0.0, 8.01, 0.025)


def probes(n):
    return [0, 5, 6, 29, 30] if n == 45 else [0, 6]


def forceparts(n):
    U = power[None, :n] * np.exp(0.12 * G[:, None])
    coh = np.exp(-0.12 * (162.0 - height[:n]) / np.maximum(U, 1.0))
    base = 0.5 * 1.225 * 24 * 3.6 * U**2
    A = 0.18 * 0.18 * base * coh
    a = 0.18 * 0.18 * base * (1.0 - coh)
    b = 0.15 * base
    f = 0.30 * 2 * np.pi * grid[1:] + 0.03 * np.arange(n)[:, None]
    p = 2 * np.pi * 0.12 / 24 * U[:, :, None] * grid[1:] + 0.015 * np.arange(n)[:, None]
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


def build(n):
    tp = time.perf_counter()
    h = len(probes(n))
    o = np.eye(n)
    I = np.vstack([o[-1:] / 0.1, np.diff(o, axis=0, prepend=0.0) / delta0])[probes(n)]
    shape = (len(S), len(R), h, n, 400)
    if not (OD / f"energy{n}.npz").exists():
        # Store a row at a time so that a job can be restarted.
        for i, si in enumerate(S):
            dst = OD / f"rec{n}_{i}.npz"
            if dst.is_file():
                continue
            H = np.empty(shape[1:])
            b = np.empty((len(R), h))
            for j, dj in enumerate(R):
                z = np.zeros(38)
                z[3] = si
                z[4] = dj
                for k, p in enumerate(I):
                    F = np.zeros((n, 401))
                    F[:, 1] = p * 1.0e5
                    x = simulate(z, n, 1, linear=True, f=F)
                    H[j, k] = (x[:, 1:] - x[:, :1]) / 1.0e5
                b[j] = I @ x[:, 0]
            np.savez(dst, H=H, b=b)
            if i % 5 == 0:
                print("response grid", n, i, time.perf_counter() - tp, flush=True)
        H = np.empty(shape)
        b = np.empty(shape[:3])
        for i in range(len(S)):
            with np.load(OD / f"rec{n}_{i}.npz") as a:
                H[i] = a["H"]
                b[i] = a["b"]
        H = H.reshape(len(S) * len(R), -1)
        e, Q = np.linalg.eigh(H @ H.T)
        m = min(32, int((e > 1.0e-14 * e[-1]).sum()))
        Q = Q[:, -m:]
        W = (Q.T @ H).reshape(m, h, n, 400)
        Q = Q.reshape(len(S), len(R), m)
        np.savez(OD / f"energy{n}.npz", Q=Q, W=W, b=b)
        del H
    with np.load(OD / f"energy{n}.npz") as a:
        Q, W, b = a["Q"], a["W"], a["b"]
    Y = rfft(W, 800)
    A, F = forceparts(n)
    U, d, E = np.linalg.svd(A, full_matrices=False)
    l = np.count_nonzero(d > d[0] * 1.0e-8)
    P = U[:, :l] * d[:l]
    det = np.empty((len(G), 4, len(W), h, 400), dtype="f8")
    for i in range(0, len(G), 8):
        T = rfft(F[i : i + 8], 800)
        det[i : i + 8] = irfft(np.einsum("ijft,abft->ijabt", T, Y), 800)[..., :400]
    np.savez(OD / f"coeff{n}.npz", Q=Q, b=b, P=P, det=det)
    print(
        "deterministic transfer",
        n,
        l,
        det.shape,
        round(time.perf_counter() - tp, 2),
        flush=True,
    )
    for r in [1, 3]:
        B = rfft(basis[:, 1:], 800)
        J = []
        for mul in mode_shape(n, r).T:
            Z = np.einsum("jk,abkt->jabt", E[:l] * mul[None], Y)
            lin = irfft(Z[:, :, :, None, :] * B, 800)[..., :400].swapaxes(-1, -2).copy()
            J.append(lin)
        lin = np.concatenate(J, axis=4).reshape(l * len(W), -1)
        # Second SVD reduces the evaluation time for the smooth wind-to-force operator.
        e, T = np.linalg.eigh(lin @ lin.T)
        mm = np.sum(e > e[-1] * 1.0e-14)
        U = T[:, -mm:]
        np.savez(OD / f"lin{n}_{r}.npz", U=U, lin=U.T @ lin)
        print(
            "affine transfer",
            n,
            r,
            lin.shape,
            mm,
            round(time.perf_counter() - tp, 2),
            flush=True,
        )


@njit(cache=True)
def weight(x, x0, dx, L, k):
    u = max(0.0, min(L - 1.0, (x - x0) / dx))
    i = max(0, min(int(u) - k // 2 + 1, L - k))
    w = np.ones(k)
    for j in range(k):
        for l in range(k):
            if j != l:
                w[j] *= (u - i - l) / (j - l)
    return i, w


@njit(cache=True, fastmath=True)
def coeffs(z, Q, b, P, det):
    n = len(z)
    nq = Q.shape[2]
    np1 = P.shape[1]
    nch = b.shape[2]
    out = np.zeros((n, np1 * nq))
    means = np.empty((n, nch, 400))
    for m in range(n):
        i, u = weight(z[m, 3], -6.0, 0.5, Q.shape[0], 6)
        j, v = weight(z[m, 4], -5.0, 1.0, Q.shape[1], 6)
        k, w = weight(z[m, 0], 0.0, 0.025, det.shape[0], 4)
        modes = np.zeros(nq)
        bias = np.zeros(nch)
        for f in range(len(u)):
            for g in range(len(v)):
                c = u[f] * v[g]
                for l in range(nq):
                    modes[l] += c * Q[i + f, j + g, l]
                for l in range(nch):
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
        for l in range(nch):
            means[m, l, :] = bias[l]
        for f in range(4):
            for hh in range(4):
                for l in range(nq):
                    c = w[f] * uv[hh] * modes[l]
                    for ch in range(nch):
                        for step in range(400):
                            means[m, ch, step] += c * det[k + f, hh, l, ch, step]
    return means, out


@lru_cache(1)
def arrays(n, r):
    with np.load(OD / f"coeff{n}.npz") as a, np.load(OD / f"lin{n}_{r}.npz") as z:
        return a["Q"], a["b"], a["P"], a["det"], z["U"], z["lin"]


def filters(n, r, z):
    q, b, p, d, T, H = arrays(n, r)
    mu, c = coeffs(z, q, b, p, d)
    return mu, ((c @ T) @ H).reshape(len(z), len(probes(n)), 400, 32 * r)


def check(n):
    for r in [1, 3]:
        z = np.random.default_rng([690597, n, r]).standard_normal((64, 6 + 32 * r))
        z[:, 0] = np.linspace(0.25, 7.0, len(z))
        mu, A = filters(n, r, z)
        pred = mu + np.einsum("njtd,nd->njt", A, z[:, 6:])
        y = np.stack([responses(simulate(u, n, r, True))[probes(n), 1:] for u in z])
        x = abs(y - pred)
        print("error", n, r, x.max((0, 2)), np.mean(x**2) ** 0.5, flush=True)
        assert x.max() < 0.002


if __name__ == "__main__":
    for n in [30, 45]:
        if not (OD / f"lin{n}_3.npz").is_file():
            build(n)
        check(n)
