import hashlib, os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
from scipy.special import ndtr, ndtri
import numpy as np

D = Path(__file__).resolve().parent
WEIGHTS = D / "signed.pt"
BOUNDS = np.array([6.61335011186913, 9.403695513452037, 12.24170526421803])
T = np.linspace(0, 8, 641)
L = np.sin(np.pi * T / 16)
Q = 0.65 * np.sin(np.pi * T / 8)
Q[-1] = 0.0


def hf_path(z):
    return z[:, 0:1] * L + (z[:, 1:2] ** 2 - 1) * Q


def peak(z):
    return np.max(np.abs(hf_path(z)), axis=1)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Network:
    def __init__(self):
        import torch

        torch.set_num_threads(1)
        from haar import load_signed_model
        from haar import inputs, predict

        assert (
            sha(WEIGHTS) == "2aaf6700b5e2ce22f2403f0db2037f336a894f2594aca6f28a2e120377232982"
        )
        self.model, _ = load_signed_model(WEIGHTS)
        self.predict = predict
        self.inputs = inputs

    def paths(self, z):
        return self.predict(self.model, self.inputs(z), full=True)[:, 0, :]

    def __call__(self, z):
        return np.abs(self.paths(z)).max(1).astype(float)

    def margin(self, z):
        return np.log(self(z)[:, None] / BOUNDS)


class Proposal:
    def __init__(self, eta=0.05, offset=0.045, mu=0.58, sigma=1.08):
        a = np.load(D / "contours.npz")
        self.x = a["x"]
        self.y = a["y"]
        self.limits = a["limits"]
        self.mu = mu
        self.sigma = sigma
        self.offset = offset
        self.eta = eta
        self.mix = np.r_[eta, np.full(3, (1 - eta) / 3)]

    def thresholds(self, x, negative):
        return np.maximum(
            np.column_stack(
                [
                    np.where(
                        negative,
                        np.interp(x, self.x, self.y[:, 1, k]),
                        np.interp(x, self.x, self.y[:, 0, k]),
                    )
                    for k in range(3)
                ]
            )
            - self.offset,
            0.0,
        )

    def weight(self, z):
        x = z[:, 0]
        y = z[:, 1]
        c = self.thresholds(x, y < 0)
        r = np.exp(0.5 * (x * x - ((x - self.mu) / self.sigma) ** 2)) / self.sigma
        q = self.eta + r * np.sum(
            (np.abs(y[:, None]) >= c) * self.mix[1:] / (2 * ndtr(-c)), axis=1
        )
        return 1.0 / q

    def draw(self, n, rng):
        u = rng.random((n, 4))
        b = np.searchsorted(self.mix.cumsum(), u[:, 0])
        x = ndtri(u[:, 1])
        neg = u[:, 2] < 0.5
        x = np.where(b == 0, x, self.mu + self.sigma * x)
        c = self.thresholds(x, neg)
        gate = np.where(b == 0, 0.0, c[np.arange(n), b - 1])
        y = -ndtri((1 - u[:, 3]) * ndtr(-gate)) * np.where(neg, -1, 1)
        z = np.column_stack([x, y])
        w = self.weight(z)
        assert (
            np.all(np.abs(y) >= gate - 1.0e-12) and np.all(np.isfinite(z)) and np.all(w > 0.0)
        )
        return z, w, b
