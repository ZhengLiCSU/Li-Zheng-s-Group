from surface import (
    ANCHOR,
    Bank,
    D,
    Design,
    Reference,
    standard_logpdf,
    targets,
    truncated_above,
)
from surface import IDX
import numpy as np
from scipy.special import logsumexp, ndtr
import json

STORIES = [5, 19, 29]
GRID = np.linspace(0.6, 8.0, 149)


class Conditional:
    name = "conditional_harmonics"

    def __init__(self, base, delta=0.060, tau=0.035, offset=0.030):
        self.base = base
        self.ref = Reference()
        self.delta = delta
        self.tau = tau
        self.shift = offset
        self.scale = np.hypot(1.0, tau)
        self.prob = base.proportions[1:].copy()
        self.prob /= self.prob.sum()
        self.bank = base.bank
        self.map = np.load(D / "envelope/response_map.npy")
        self.factor = np.ones((1 + len(STORIES), len(IDX)))
        self.factor[1:] *= 1.5
        self.factor[:, -1] *= 2.0
        self.factor = self.factor.ravel()

    def marginal(self, z):
        """log q(u)/phi_6(u), u has wind, excitation amplitudes, stiffness/mass, damping, phase."""
        b = self.bank
        idx = b.index(z)
        N = b.N[idx, :, :4]
        v2 = np.maximum(0.0, 1 - (N * N).sum(2))
        loc = np.einsum("ij,ikj->ik", z[:, 1:5], N) - b.B[idx]
        val = []
        for q in self.base.q[1:]:
            h = ndtr((loc + q.shift) / np.sqrt(q.tau**2 + v2))
            with np.errstate(divide="ignore"):
                val.append(q.logratio[idx] + np.log((q.factor[idx] * h).sum(1)))
        return logsumexp(np.array(val).T + np.log(self.prob), axis=1) + ANCHOR * (
            z[:, 0] - 0.5 * ANCHOR
        )

    def maps(self, z):
        u = np.clip((z[:, 0] - GRID[0]) / (GRID[1] - GRID[0]), 0.0, len(GRID) - 1)
        i = np.minimum(u.astype(int), len(GRID) - 2)
        w = (u - i)[:, None, None]
        s = np.clip(z[:, 3], -4, 4)
        d = np.clip(z[:, 4], -4, 4)
        par = np.column_stack((s * 0 + 1, s, s * s, d, d * d))

        def interp(k):
            return np.einsum("ij,ijkl->ikl", par, self.map[k])

        a = interp(i) * (1 - w) + interp(i + 1) * w
        phi = 2 * np.pi * (0.5 + 0.16 * np.tanh(z[:, 5]))
        T = np.exp(0.1 * z[:, 1]).clip(0.05 / 0.18, 0.45 / 0.18)
        V = np.exp(0.15 * z[:, 2]).clip(0.03 / 0.15, 0.45 / 0.15)
        uv = np.column_stack(
            [T * np.cos(phi), T * np.sin(phi), V * np.cos(phi), V * np.sin(phi)]
        )
        det = np.einsum("ijk,ik->ij", a[:, :, 32:], uv)
        sig = np.maximum(1e-12, np.linalg.norm(a[:, :, :32], axis=2))
        h = a[:, :, :32] / sig[:, :, None]
        sig *= T[:, None]
        return (
            h,
            ((1.0 - det) / sig - self.shift) / self.scale,
            ((1.0 + det) / sig - self.shift) / self.scale,
        )

    def draw_h(self, z, rng, draw):
        h, a, b = self.maps(z)
        p = np.column_stack([self.factor * ndtr(-a), self.factor * ndtr(-b)])
        mass = p.sum(1)
        okay = mass > 1.0e-220
        if draw:
            i = np.arange(len(z))
            cdf = np.cumsum(p, axis=1)
            pick = np.minimum(
                (rng.random((len(z), 1)) * cdf[:, -1:] >= cdf).sum(1), cdf.shape[1] - 1
            )
            direction = (
                h[i, pick % len(self.factor)]
                * np.where(pick >= len(self.factor), -1.0, 1.0)[:, None]
            )
            value = truncated_above(np.column_stack([a, b])[i, pick], rng)
            y = rng.normal(size=(len(z), 32))
            proj = ((y * direction).sum(1) + self.tau * rng.normal(size=len(z))) / self.scale
            z[:, 6:] = y + np.where(okay, (value - proj) / self.scale, 0)[:, None] * direction
        dot = np.einsum("ijk,ik->ij", h, z[:, 6:])
        ratio = (
            (
                ndtr((dot - self.scale * a) / self.tau)
                + ndtr((-dot - self.scale * b) / self.tau)
            )
            * self.factor
        ).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(okay, np.log(ratio) - np.log(mass), 0.0)

    def component(self, z, rng=None, draw=False):
        h = np.empty(len(z))
        for j in range(0, len(z), 32):
            sl = slice(j, j + 32)
            h[sl] = self.draw_h(z[sl], rng, draw)
        return h + self.marginal(z)

    def sample(self, n, rng):
        idx = rng.choice(
            len(self.prob) + 1, n, p=np.r_[self.delta, (1 - self.delta) * self.prob]
        )
        z = np.empty((n, 38))
        for i, q in enumerate(self.base.q):
            m = (idx == i).sum()
            if m:
                z[idx == i] = q.sample(m, rng)
        z1 = z[idx > 0]
        if len(z1):
            self.component(z1, rng, True)
            z[idx > 0] = z1
        return z

    def logpdf(self, z):
        return np.logaddexp(
            np.log(self.delta) + self.ref.logpdf(z),
            np.log1p(-self.delta) + standard_logpdf(z) + self.component(z),
        )

    def weights(self, z):
        return np.exp(targets(z) - self.logpdf(z)[:, None])
