"""Two distinct mechanical systems under the same family of lateral wind loads.
SI units. Input order is (speed,intensity,lift,mechanics,damping,phase,harmonics).
The upper wind reference height (162 m) does not change with the structure.
"""

from pathlib import Path
from functools import lru_cache
import os

for k in (
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"
import numpy as np
from scipy.linalg import eigh
from numba import njit
from wind import basis, t, height, power, forces
from plane import Plane

DT = 0.05
N = 30
MS = 1.2e6
eta = 0.02
target_T = 4.20
grid = np.arange(401) * DT
delta0 = 0.002 * 3.6
D = np.eye(N) - np.eye(N, k=-1)
krel = 1.0 - 0.4 * np.arange(N) / (N - 1)
k0 = MS * (2 * np.pi / target_T) ** 2 / eigh(D.T @ (krel[:, None] * D), eigvals_only=True)[0]
stiff = k0 * krel
wn, V = eigh(D.T @ (stiff[:, None] * D) / MS)
wn = np.sqrt(wn)


@lru_cache(None)
def mode_shape(n, r):
    if r == 1:
        return np.ones((n, 1))
    assert r == 3
    theta = np.pi * height[:n] / 162.0
    A = np.c_[
        np.sqrt(0.60) * np.ones(n),
        np.sqrt(0.40) * np.cos(theta),
        np.sqrt(0.40) * np.sin(theta),
    ]
    np.testing.assert_allclose((A * A).sum(1), 1.0, atol=2e-15)
    assert np.linalg.matrix_rank(A) == r
    return A


def loads(z, n, r):
    assert len(z) == 6 + 32 * r
    wind = power[:n] * np.exp(0.12 * z[0])
    j = np.arange(n)
    I = np.clip(0.18 * np.exp(0.10 * z[1]), 0.05, 0.45)
    cf = np.clip(0.15 * np.exp(0.15 * z[2]), 0.03, 0.45)
    ph = 2 * np.pi * (0.50 + 0.16 * np.tanh(z[5]))
    coh = np.exp(-0.12 * (162.0 - height[:n]) / np.maximum(wind, 1.0))
    buff = mode_shape(n, r) @ (z[6:].reshape(r, 32) @ basis)
    local = coh[:, None] * buff + (1.0 - coh[:, None]) * np.sin(
        2 * np.pi * 0.30 * t + (ph + 0.03 * j)[:, None]
    )
    vort = cf * np.sin((2 * np.pi * 0.12 / 24 * wind)[:, None] * t + (ph + 0.015 * j)[:, None])
    f = (0.5 * 1.225 * 24 * 3.6 * wind**2)[:, None] * (0.18 * I * local + vort)
    f[:, 0] = 0.0
    return f


def matrices(z):
    m = MS * np.exp(0.08 * z[3])
    k = stiff * np.exp(0.10 * z[3])
    ratio = np.clip(0.012 * np.exp(0.10 * z[4]), 0.004, 0.08)
    freq = wn[:2] * np.exp(0.01 * z[3])
    b = 2 * ratio / freq.sum()
    return m, k, b * freq.prod(), b


@njit(cache=True)
def _integrate(m, k, a, b, f, dt, gamma, beta, alpha):
    # Newton iteration with a tridiagonal consistent tangent.
    n, steps = f.shape
    Y = np.zeros_like(f)
    x = np.zeros(n)
    v = x.copy()
    ac = x.copy()
    pred = x.copy()
    rhs = x.copy()
    d = x.copy()
    off = x.copy()
    rr = x.copy()
    dx = x.copy()
    gt = x.copy()
    diag = x.copy()
    c1 = 1.0 / (beta * dt * dt)
    c2 = gamma / (beta * dt)
    maxerr = 0.0
    maxit = 0
    for it in range(1, steps):
        for j in range(n):
            pred[j] = x[j] + dt * v[j] + (0.5 - beta) * dt * dt * ac[j]
            v[j] += dt * (1 - gamma) * ac[j]
            d[j] = c2 * pred[j] - v[j]
            x[j] = pred[j]
        for j in range(n):
            lo = d[j - 1] if j else 0.0
            cd = k[j] * (d[j] - lo)
            if j + 1 < n:
                cd -= k[j + 1] * (d[j + 1] - d[j])
            rhs[j] = f[j, it] + m * (c1 * pred[j] + a * d[j]) + b * cd
        for loop in range(14):
            for j in range(n):
                u = x[j] - (x[j - 1] if j else 0.0)
                w = alpha * (u / delta0) ** 2
                gt[j] = k[j] * u * (1.0 + c2 * b + w)
                off[j] = k[j] * (1.0 + c2 * b + 3.0 * w)
            for j in range(n):
                r = rhs[j] - m * (c1 + c2 * a) * x[j] - gt[j]
                w = m * (c1 + c2 * a) + off[j]
                if j + 1 < n:
                    r += gt[j + 1]
                    w += off[j + 1]
                if j:
                    fac = off[j] / diag[j - 1]
                    r += fac * rr[j - 1]
                    w -= fac * off[j]
                diag[j] = w
                rr[j] = r
            err = 0.0
            for j in range(n - 1, -1, -1):
                u = rr[j]
                if j + 1 < n:
                    u += off[j + 1] * dx[j + 1]
                dx[j] = u / diag[j]
                x[j] += dx[j]
                err = max(err, abs(dx[j]))
            if err < 1.0e-11 or alpha == 0.0:
                break
        if err >= 1.0e-11 and alpha != 0.0:
            raise RuntimeError("shear convergence")
        maxerr = max(maxerr, err)
        maxit = max(maxit, loop + 1)
        for j in range(n):
            ac[j] = c1 * (x[j] - pred[j])
            v[j] += dt * gamma * ac[j]
            Y[j, it] = x[j]
    return Y, maxit, maxerr


@lru_cache(None)
def plane():
    return Plane()


def simulate(z, n, r, linear=False, f=None, dt=DT, return_info=False):
    if f is None:
        f = loads(z, n, r)
    if n == 45:
        u, _, it, err = plane().simulate(z, linear=linear, F=f, dt=dt, extra=True)
    else:
        assert n == N
        u, it, err = _integrate(
            *matrices(z),
            np.ascontiguousarray(f),
            dt,
            0.505,
            0.25250625,
            0.0 if linear else eta,
        )
    if not np.isfinite(u).all():
        raise ArithmeticError("nonfinite displacement")
    if return_info:
        return u, it, err
    return u


def responses(u):
    n = u.shape[-2]
    return np.concatenate(
        [u[..., -1:, :] / 0.10, np.diff(u, axis=-2, prepend=0.0) / delta0], axis=-2
    )


def pair(u):
    d = responses(u)
    return np.stack([np.abs(d[..., 0, :]).max(-1), np.abs(d[..., 1:, :]).max((-2, -1))], -1)


def check():
    f0 = np.random.default_rng(434135)
    from scipy.linalg import solve

    for nr in [1, 3]:
        z = f0.normal(size=6 + 32 * nr)
        z[0] = 4.7
        if nr == 1:
            f = forces(z)[0]
            f[:, 0] = 0.0
            np.testing.assert_allclose(loads(z, 45, 1), f, atol=1e-8)
        u = simulate(z, N, nr)
        v = np.zeros_like(u)
        ac = v.copy()
        m, k, a, b = matrices(z)
        P = loads(z, N, nr)
        K = D.T @ (k[:, None] * D)
        C = a * m * np.eye(N) + b * K
        gm = 0.505
        bt = 0.25250625
        for j in range(1, 401):
            ac[:, j] = (
                u[:, j] - u[:, j - 1] - DT * v[:, j - 1] - (0.5 - bt) * DT**2 * ac[:, j - 1]
            ) / (bt * DT**2)
            v[:, j] = v[:, j - 1] + DT * ((1 - gm) * ac[:, j - 1] + gm * ac[:, j])
        d = D @ u
        error = np.max(
            np.abs(
                m * ac + C @ v + D.T @ (k[:, None] * d * (1.0 + eta * (d / delta0) ** 2)) - P
            )
        )
        print(
            "rank",
            nr,
            "equilibrium max residual, N",
            error,
            "peak force, N",
            abs(P).max(),
            flush=True,
        )
        assert error < 0.001
    print("shear k and periods", k0, 2 * np.pi / wn[:3], flush=True)


if __name__ == "__main__":
    check()
