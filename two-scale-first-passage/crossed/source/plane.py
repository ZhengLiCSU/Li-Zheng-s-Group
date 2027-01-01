"""45-storey plane frame. Physical joint coordinates, nonlinear axial extension.
Units: N, m, kg, s. Ground is fixed. Each level has 4 nodes (y,z,theta_x).
"""

import numpy as np, os, time
from members import beam, M0, GRAVITY
from wind import forces, peaks, rayleigh
from scipy.linalg import cholesky_banded, cho_solve_banded
from numba import njit
from pathlib import Path

nd = 540
bw = 15


def band(M):
    B = np.zeros((bw, nd))
    for i in range(bw):
        B[i, i:] = M.diagonal(-i)
    return B.T.copy()


def factor(B):
    return np.ascontiguousarray(
        cholesky_banded(
            np.stack([np.roll(B[:, i], -i) for i in range(bw)]), lower=True, check_finite=False
        ).T
    )


@njit(cache=True)
def solve(L, v):
    x = v.copy()
    for i in range(540):
        x[i] /= L[i, 0]
        q = x[i]
        for r in range(1, min(15, 540 - i)):
            x[i + r] -= q * L[i, r]
    for i in range(539, -1, -1):
        for r in range(1, min(15, 540 - i)):
            x[i] -= x[i + r] * L[i, r]
        x[i] /= L[i, 0]
    return x


@njit(cache=True)
def mul(M, x):
    v = np.zeros(540)
    for i in range(540):
        a = M[i, 0] * x[i]
        for r in range(1, min(i + 1, 15)):
            a += M[i, r] * x[i - r]
            v[i - r] += M[i, r] * x[i]
        v[i] += a
    return v


@njit(cache=True)
def add_geo(u, idx, H, B, J, e):
    # gradient of the excess strain energy relative to the elastic frame,
    # EA/(2L) * [(b.u + u.H.u/2)^2 - (b.u)^2].
    f = np.zeros(552)
    u6 = np.empty(6)
    h = np.empty(6)
    for i in range(len(idx)):
        lin = 0.0
        quad = 0.0
        for j in range(6):
            ix = idx[i, j]
            u6[j] = u[ix] if ix >= 0 else 0.0
            lin += B[i, j] * u6[j]
        for j in range(6):
            v = 0.0
            for k in range(6):
                v += H[i, j, k] * u6[k]
            h[j] = v
            quad += v * u6[j]
        quad *= 0.5
        for j in range(6):
            f[idx[i, j]] += J[i] * ((lin + quad) * h[j] + quad * B[i, j])
    return e * f[:540]


@njit(cache=True)
def advance(L, P, Q, G, idx, H, B, J, e, U0, f0, F, dt, tol, g, b, linear):
    n = F.shape[1]
    out = np.zeros((45, n))
    w = np.zeros(540)
    v = w.copy()
    f1 = w.copy()
    f2 = w.copy()
    itmax = 0
    tot = 0
    worst = 0.0
    out[:, 0] = U0[::12]
    for k in range(1, n):
        rhs = mul(P, w) + mul(Q, v)
        for j in range(45):
            rhs[12 * j] += (
                dt
                * dt
                * (
                    b * F[j, k]
                    + (0.5 + g - 2 * b) * F[j, k - 1]
                    + (0.5 - g + b) * F[j, max(0, k - 2)]
                )
            )
        if linear:
            q = solve(L, rhs)
        else:
            if k > 1:
                rhs -= dt * dt * ((0.5 + g - 2 * b) * f1 + (0.5 - g + b) * f2)
            x = 2 * w - v
            for it in range(14):
                f = add_geo(x + U0, idx, H, B, J, e) - f0 - mul(G, x)
                q = solve(L, rhs - b * dt * dt * f)
                err = np.max(np.abs(q - x))
                if err < tol:
                    break
                x = q
            if err >= tol:
                raise RuntimeError("Nonlinear step not converged")
            if k == 1:
                f2 = np.zeros(540)
            else:
                f2 = f1
            f1 = add_geo(q + U0, idx, H, B, J, e) - f0 - mul(G, q)
            tot += it + 1
            itmax = max(itmax, it + 1)
            worst = max(worst, err)
        v = w
        w = q
        out[:, k] = w[::12] + U0[::12]
    return out, tot, itmax, worst


def assemble():
    K, M, Mf = (np.zeros((552, 552)) for _ in range(3))
    idx = []
    hs = []
    bs = []
    js = []

    def member(i, j, vec, tag, n):
        dims = [None, (0.65, 0.65), (0.30, 0.45), (0.25, 0.25)]
        kk, mm, hh, EA, ex = beam(*vec, tag, *dims[tag])
        # Plane kinematics. X-spanning ties have identical displacements at each end.
        ids = np.r_[1, 2, 3, 7, 8, 9]
        ind = np.r_[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
        for dest, src in ((K, kk), (M, mm)):
            block = src[np.ix_(ids, ids)] * n
            if i == j:
                dest[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] += block.reshape(2, 3, 2, 3).sum(
                    (0, 2)
                )
            else:
                dest[np.ix_(ind, ind)] += block
        if i != j:
            idx.append(ind - 12)
            hs.append(hh[np.ix_(ids, ids)])
            bs.append(np.r_[-ex[1:], 0, ex[1:], 0])
            js.append(EA * n)

    for k in range(1, 46):
        for j in range(4):
            i = k * 4 + j
            member(i - 4, i, (0.0, 0.0, 3.6), 1, 4)
            member(i, i, (8.0, 0.0, 0.0), 2, 3)
            if j < 3:
                member(i, i + 1, (0.0, 8.0, 0.0), 2, 4)
            if j in (0, 3):
                member(i - 4, i, (8.0, 0.0, 3.6), 3, 6)
            Mf[3 * i, 3 * i] = Mf[3 * i + 1, 3 * i + 1] = M0 / 4
    arrays = [np.array(x) for x in (idx, hs, bs, js)]
    mats = [m[12:, 12:] for m in (K, M, Mf)]
    for m in mats:
        assert np.max(abs(np.tril(m, -bw))) == 0
    return *mats, *arrays


def tangent(u, idx, H, B, J):
    G = np.zeros((552, 552))
    t = u[idx] * (idx >= 0)
    h = np.einsum("ijk,ik->ij", H, t)
    a = np.sum(t * (B + 0.5 * h), axis=1)
    d = (
        H * a[:, None, None]
        + np.einsum("ij,ik->ijk", B + h, B + h)
        - np.einsum("ij,ik->ijk", B, B)
    )
    np.add.at(G, (idx[:, :, None], idx[:, None, :]), J[:, None, None] * d)
    return G[:540, :540]


class Plane:
    def __init__(self):
        self.K, self.M, self.Mf, *self.arr = assemble()
        self.f = np.zeros(540)
        self.f[1::3] = -M0 * GRAVITY / 4
        self.L = factor(band(self.K))
        self.u = solve(self.L, self.f)
        self.k = band(self.K)
        self.m = band(self.M)
        self.mf = band(self.Mf)

    def gravity(self, z):
        ratio = np.exp(-0.02 * z[3])
        u = ratio * self.u
        for i in range(9):
            rn = ratio * self.f - self.K @ u - add_geo(u, *self.arr, 1.0)
            G = tangent(u, *self.arr)
            if np.max(abs(rn)) < 0.005:
                break
            du = solve(factor(band(self.K + G)), rn)
            u += du
        if np.max(abs(rn)) > 0.005:
            raise RuntimeError("static equilibrium")
        return u, band(G)

    def simulate(self, z, linear=False, dt=0.05, tol=1.0e-10, extra=False, F=None):
        e = np.exp(0.1 * z[3])
        m = np.exp(0.08 * z[3])
        u, G = self.gravity(z)
        G *= e
        K = e * self.k + G
        M = self.m + self.mf * m
        a, beta = rayleigh(z)
        C = a * M + beta * K
        g = 0.505
        b = 0.25250625
        L = factor(M + g * dt * C + b * dt**2 * K)
        P = 2 * M + (2 * g - 1) * dt * C - (0.5 + g - 2 * b) * dt**2 * K
        Q = -M + (1 - g) * dt * C - (0.5 - g + b) * dt**2 * K
        if F is None:
            F = forces(z)[0]
            F[:, 0] = 0.0
        sol = advance(
            L, P, Q, G, *self.arr, e, u, add_geo(u, *self.arr, e), F, dt, tol, g, b, linear
        )
        return sol if extra else sol[0]
