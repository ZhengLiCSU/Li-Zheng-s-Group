"""Regenerate two auxiliary proposal tables. The linear maps only determine sampling.
The scored events are evaluated with the nonlinear physical-coordinate model.
"""

import os, sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.linalg import eigh
from scipy.signal import lfilter
from time import perf_counter

HERE = Path(__file__).resolve().parent
D = HERE / "src" / "frame" / "assets"
sys.path.insert(0, str(D / "code"))
from wind import t, height, j, power, basis
from is_cells import cell_geometry


def rayleigh(z):
    wn = (
        2
        * np.sqrt(1.0e9 / 1.4e6)
        * np.exp(0.01 * z[3])
        * np.sin(np.pi * np.array([1.0, 3.0]) / 182)
    )
    b = 2 * np.clip(0.012 * np.exp(0.1 * z[4]), 0.004, 0.08) / wn.sum()
    return b * wn.prod(), b


class LinearProposal:
    def __init__(self, modes=None, geo=1.0, damp_geo=1.0):
        d = np.load(HERE / "projection.npz")
        ind = np.arange(len(d["ids"])) if modes is None else np.array(modes)
        for k in ("K0", "Kg", "Ms", "Mf"):
            setattr(self, k, d[k][np.ix_(ind, ind)])
        for k in ("B", "O", "Y"):
            setattr(self, k, d[k][:, ind])
        self.U0 = d["U0"]
        self.geo = geo
        self.damp_geo = damp_geo
        self.J = np.diff(self.Y, axis=0, prepend=0.0)

    def matrices(self, z):
        mass = np.exp(0.08 * z[3])
        E = np.exp(0.10 * z[3])
        M = self.Ms + self.Mf * mass
        K = self.K0 * E + self.Kg * (self.geo * mass)
        a, b = rayleigh(z)
        C = a * M + b * (self.K0 * E + self.Kg * (self.damp_geo * mass))
        return M, C, K


EDGES = np.r_[-np.inf, np.arange(1.0, 7.51, 0.065), np.inf]
PHASE = np.r_[-np.inf, np.arctanh(np.linspace(-0.95, 0.95, 20)), np.inf]
ANCHOR = 3.7
FLOORS = [4, 5, 6, 17, 19, 21, 27, 29, 31]
IDX = np.arange(60, 401, 4)


def loads(w):
    U = power * np.exp(0.12 * w)
    a = 0.5 * 1.225 * 24 * 3.6 * U**2
    coh = np.exp(-0.12 * (162 - height) / np.maximum(U, 1.0))
    harmonics = (a * 0.18 * 0.18 * coh)[None, :, None] * basis[:, None, :]
    local = 2 * np.pi * 0.30 * t + 0.03 * j[:, None]
    vortex = 2 * np.pi * 0.12 / 24 * U[:, None] * t + 0.015 * j[:, None]
    x = (a * 0.18 * 0.18 * (1 - coh))[:, None]
    y = (a * 0.15)[:, None]
    return np.concatenate(
        [
            harmonics,
            [x * np.sin(local), x * np.cos(local), y * np.sin(vortex), y * np.cos(vortex)],
        ]
    )


def system(m, s, d):
    z = np.zeros(38)
    z[3:5] = [s, d]
    M, C, K = m.matrices(z)
    lam, R = eigh(K, M)
    c = np.diag(R.T @ C @ R)
    dt, g, b = 0.05, 0.505, 0.25250625
    num = np.array([b, 0.5 + g - 2 * b, 0.5 - g + b]) * dt**2
    den = (
        np.array([1.0, -2.0, 1.0])
        + c[:, None] * np.array([g, 1 - 2 * g, g - 1]) * dt
        + lam[:, None] * num
    )
    O = np.vstack(
        [m.O[-1] / 0.1, np.diff(m.O, axis=0, prepend=0)[np.array(FLOORS) - 1] / 0.0072]
    )
    return (m.B @ R).T, O @ R, num, den


def projected(sys, F):
    T, O, num, den = sys
    a = T @ F
    a[:, :, 0] = 0.0
    for k, coeff in enumerate(den):
        a[:, k, :] = lfilter(num, coeff, a[:, k, :], axis=1)
    return (O @ a[:, :, IDX]).reshape(len(F), -1)


def planes(R, d3, d4, phase, keep=100):
    amp = np.maximum(1.0e-10, np.linalg.norm(R[:32], axis=0))
    H = R[:32] / amp
    l3 = (H * d3[:32]).sum(0) / amp
    l4 = (H * d4[:32]).sum(0) / amp
    p = 2 * np.pi * (0.5 + 0.16 * np.tanh(phase))
    phase_mat = np.column_stack((np.cos(p), np.sin(p)))
    rot = np.vstack([phase_mat, -phase_mat])
    b0, b3, b4 = [rot @ v[32:34] for v in (R, d3, d4)]
    v0, v3, v4 = [rot @ v[34:] for v in (R, d3, d4)]
    u1, u2, u3, u4 = 0.0, 0.0, -1.0, 0.0
    for _ in range(7):
        b = b0 + b3 * (u3 + 1) + b4 * u4
        v = v0 + v3 * (u3 + 1) + v4 * u4
        sig = amp * np.exp(np.clip(l3 * (u3 + 1) + l4 * u4, -2.0, 2.0))
        r = np.exp(0.15 * u2 - 0.1 * u1)
        k = (np.exp(-0.1 * u1) - v * r - b) / sig
        c1 = -0.1 * (k + b / sig)
        c2 = -0.15 * v * r / sig
        c3 = -(v3 * r + b3) / sig - k * l3
        c4 = -(v4 * r + b4) / sig - k * l4
        norm = np.sqrt(1 + c1 * c1 + c2 * c2 + c3 * c3 + c4 * c4)
        beta = (k - c1 * u1 - c2 * u2 - c3 * u3 - c4 * u4) / norm
        step = np.maximum(beta, 0) / norm
        u1, u2, u3, u4 = [
            0.3 * u + 0.7 * np.clip(-c * step, -4, 4)
            for u, c in zip((u1, u2, u3, u4), (c1, c2, c3, c4))
        ]
    # Retain the roof and the most exposed storey in each of three height bands per time.
    m = len(phase)
    B = beta.reshape(2 * m, -1, len(IDX))
    candidates = np.concatenate(
        [
            (B[:, i:k].argmin(axis=1) + i) * len(IDX) + np.arange(len(IDX))
            for i, k in ((0, 1), (1, 4), (4, 7), (7, 10))
        ],
        axis=1,
    )
    which = np.arange(2 * m)[:, None]
    scores = beta[which, candidates].reshape(2, m, -1).transpose(1, 0, 2).reshape(m, -1)
    cols = np.argsort(scores, axis=1)[:, :keep]
    rows = np.arange(m)[:, None] + m * (cols // candidates.shape[1])
    index = (rows, candidates[rows, cols % candidates.shape[1]])
    normal = (
        np.concatenate(
            [
                -np.stack([c[index] for c in (c1, c2, c3, c4)], axis=-1),
                H.T[index[1]] * np.where(rows >= m, -1.0, 1.0)[:, :, None],
            ],
            axis=2,
        )
        / norm[index][:, :, None]
    )
    return normal, beta[index], (index[1] // len(IDX))


def build_planes(path):

    model = LinearProposal()
    systems = [
        system(model, s, d) for s, d in ((-1, 0), (-0.5, 0), (-1.5, 0), (-1, 0.5), (-1, -0.5))
    ]
    bank = []
    for w in cell_geometry(EDGES, ANCHOR)[1]:
        F = loads(w)
        R, r1, r2, r3, r4 = [projected(sys, F) for sys in systems]
        bank.append(planes(R, r1 - r2, r3 - r4, cell_geometry(PHASE, 0.0)[1]))
    N, B, I = map(np.concatenate, zip(*bank))
    np.testing.assert_allclose(np.linalg.norm(N, axis=2), 1, rtol=1e-9)
    np.savez_compressed(path, N=N, B=B, I=I, edges=EDGES, phase=PHASE)


STORIES = [5, 19, 29]
GRID = np.linspace(0.6, 8.0, 149)


def build_maps():
    t = perf_counter()
    m = LinearProposal()
    systems = [system(m, s, d) for s, d in ((0, 0), (-2, 0), (2, 0), (0, -1.5), (0, 1.5))]
    choices = [0] + [FLOORS.index(i) + 1 for i in STORIES]
    maps = []
    for w in GRID:
        F = loads(w)
        a, b, c, d, e = [
            projected(sys, F).reshape(36, -1, len(IDX))[:, choices].reshape(36, -1).T
            for sys in systems
        ]
        maps.append(
            np.stack([a, (c - b) / 4, (b + c - 2 * a) / 8, (e - d) / 3, (d + e - 2 * a) / 4.5])
        )
    np.save(D / "envelope/response_map.npy", np.array(maps))
    print("response map built", np.shape(maps), "seconds", perf_counter() - t)


if __name__ == "__main__":
    out = D / "envelope"
    out.mkdir(exist_ok=True, parents=True)
    build_planes(out / "bank.npz")
    build_maps()
