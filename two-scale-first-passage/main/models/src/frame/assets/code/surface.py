from pathlib import Path

D = Path(__file__).resolve().parents[1]
import numpy as np
from scipy.special import logsumexp, ndtr
from is_cells import FREE, cell_geometry, truncated_cell
from is_reference import MEANS, Reference, standard_logpdf, targets, truncated_above

EDGES = np.r_[-np.inf, np.arange(1.0, 7.51, 0.065), np.inf]
PHASE = np.r_[-np.inf, np.arctanh(np.linspace(-0.95, 0.95, 20)), np.inf]
ANCHOR = 3.7
IDX = np.arange(60, 401, 4)


class Bank:
    def __init__(self, path):
        with np.load(path) as f:
            self.N, self.B, self.I = [f[key] for key in ("N", "B", "I")]
            np.testing.assert_array_equal(f["edges"], EDGES)
            np.testing.assert_array_equal(f["phase"], PHASE)
        self.p0 = cell_geometry(EDGES, ANCHOR)[0]
        self.p5 = cell_geometry(PHASE, 0.0)[0]
        self.base = np.outer(self.p0, self.p5).ravel()
        self.p = np.array(
            [np.outer(cell_geometry(EDGES, mu)[0], self.p5).ravel() for mu in MEANS]
        )

    def index(self, z):
        return (
            (np.searchsorted(EDGES, z[:, 0], side="right") - 1) * len(self.p5)
            + np.searchsorted(PHASE, z[:, 5], side="right")
            - 1
        )

    def scores(self, z):
        i = self.index(z)
        out = np.empty((len(i), self.B.shape[1]))
        for k in range(0, len(i), 256):
            g = slice(k, k + 256)
            out[g] = np.einsum("ijk,ik->ij", self.N[i[g]], z[g][:, FREE]) - self.B[i[g]]
        return i, out


class Envelope:
    def __init__(self, bank, tau, shift, drift=1.0, power=1.0):
        self.bank = bank
        self.name = "envelope_%g_%g_%g_%g" % (tau, shift, drift, power)
        self.tau = tau
        self.shift = shift
        self.scale = np.hypot(tau, 1.0)
        self.threshold = (bank.B - shift) / self.scale
        self.factor = np.where(bank.I == 0, 1.0, drift)
        prob = ndtr(-self.threshold) * self.factor
        self.tot = np.maximum(prob.sum(axis=1), 1.0e-290)
        self.cond = (prob / self.tot[:, None]).cumsum(1)
        self.cond[:, -1] = 1.0
        m = bank.p * self.tot**power
        self.cell = (m / m.sum(1, keepdims=True)).mean(0)
        self.logratio = np.log(self.cell) - np.log(bank.base) - np.log(self.tot)

    def sample(self, n, rng):
        a = self.bank
        idx = rng.choice(len(self.cell), size=n, p=self.cell)
        w, p = np.divmod(idx, len(a.p5))
        z = rng.normal(size=(n, 38))
        z[:, 0] = truncated_cell(EDGES, ANCHOR, w, rng)
        z[:, 5] = truncated_cell(PHASE, 0.0, p, rng)
        comp = (rng.random((n, 1)) >= self.cond[idx]).sum(1)
        direction = a.N[idx, comp]
        val = truncated_above(self.threshold[idx, comp], rng)
        old = ((z[:, FREE] * direction).sum(1) + self.tau * rng.normal(size=n)) / self.scale
        z[:, FREE] += ((val - old) / self.scale)[:, None] * direction
        return z

    def logpdf(self, z, cache=None):
        idx, gap = self.bank.scores(z) if cache is None else cache
        mult = (self.factor[idx] * ndtr((gap + self.shift) / self.tau)).sum(1)
        with np.errstate(divide="ignore"):
            return (
                standard_logpdf(z)
                + ANCHOR * (z[:, 0] - 0.5 * ANCHOR)
                + self.logratio[idx]
                + np.log(mult)
            )


class Design:
    name = "wind_response_envelope"

    def __init__(self, bank, parameters, coeff):
        self.q = [Reference()] + [Envelope(bank, *p) for p in parameters]
        self.bank = bank
        self.proportions = np.asarray(coeff)
        assert (
            np.isclose(self.proportions.sum(), 1.0, atol=1e-12, rtol=0)
            and min(self.proportions) > 0.0
        )

    def sample(self, n, rng):
        i = rng.choice(len(self.q), p=self.proportions, size=n)
        z = np.empty((n, 38))
        for j, q in enumerate(self.q):
            if (i == j).any():
                z[i == j] = q.sample(int((i == j).sum()), rng)
        return z

    def log_components(self, z):
        cache = self.bank.scores(z)
        return np.column_stack(
            [self.q[0].logpdf(z)] + [q.logpdf(z, cache) for q in self.q[1:]]
        )

    def logpdf(self, z):
        return logsumexp(self.log_components(z) + np.log(self.proportions), axis=1)

    def weights(self, z):
        return np.exp(targets(z) - self.logpdf(z)[:, None])
