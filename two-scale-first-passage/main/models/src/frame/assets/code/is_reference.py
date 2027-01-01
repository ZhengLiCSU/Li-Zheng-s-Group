from pathlib import Path
import json
import numpy as np
from scipy.special import gammaln, ive, log_ndtr, logsumexp, ndtri_exp
from scipy.stats import vonmises_fisher

D = 38
WINDS = np.array([50.0, 45.0, 40.0])
MEANS = np.log(WINDS / 35.0) / 0.12
LOG_SQRT_2PI = np.log(2.0 * np.pi) * 0.5


def standard_logpdf(z):
    return -0.5 * np.einsum("ij,ij->i", z, z) - z.shape[1] * LOG_SQRT_2PI


def targets(z):
    """Return log target densities in the same 38-dimensional coordinates."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] != D or not np.isfinite(z).all():
        raise ValueError("Expected a finite (N,38) array.")
    return standard_logpdf(z)[:, None] + z[:, :1] * MEANS - 0.5 * MEANS**2


def truncated_above(threshold, rng):
    """Standard normal conditional on exceeding a threshold."""
    u = rng.random(np.shape(threshold))
    return -ndtri_exp(log_ndtr(-threshold) + np.log1p(-u))


class Reference:
    name = "original"

    def __init__(self, parameters=None):
        if parameters is None:
            parameters = json.loads(
                Path(__file__).with_name("reference_design.json").read_text(encoding="utf-8")
            )
        self.parameters = parameters
        self.direction = np.array(parameters["direction"])
        if self.direction.shape != (D,) or abs(self.direction @ self.direction - 1.0) > 1e-12:
            raise ValueError("Invalid tilt direction.")
        np.testing.assert_allclose(
            parameters["target_wind_means"], MEANS, atol=1e-14, rtol=0.0
        )
        self.parts = parameters["components"]
        self.mixture = np.array(parameters["outer_mixture"])
        self.old = np.array(parameters["component_probabilities"])
        self.projected = parameters["threshold"] - MEANS * self.direction[0]
        self.p_radial = np.array([c["mass"] for c in self.parts])
        for p in (self.mixture, self.old, self.p_radial):
            if not (np.all(p > 0) and abs(p.sum() - 1.0) < 1e-12):
                raise ValueError("Invalid mixture mass.")

    def sample(self, n, rng):
        z = rng.standard_normal((n, D))
        kind = rng.choice(3, n, p=self.mixture)
        idx = np.flatnonzero(kind == 0)
        old_idx = rng.choice(7, len(idx), p=self.old)
        reg = old_idx < 3
        z[idx[reg], 0] += MEANS[old_idx[reg]]
        tail = (old_idx >= 3) & (old_idx < 6)
        j = idx[tail]
        shift = old_idx[tail] - 3
        if len(j):
            t = truncated_above(self.projected[shift], rng)
            z[j] += (t - z[j] @ self.direction)[:, None] * self.direction
            z[j, 0] += MEANS[shift]
        broad = idx[old_idx == 6]
        z[broad, 0] = z[broad, 0] * self.parameters["wind_sd"] + self.parameters["wind_mean"]
        reg = np.flatnonzero(kind == 1)
        z[reg, 0] += rng.choice(MEANS, len(reg))
        idx = np.flatnonzero(kind == 2)
        component = rng.choice(len(self.parts), len(idx), p=self.p_radial)
        for k, c in enumerate(self.parts):
            j = idx[component == k]
            if not len(j):
                continue
            if c["kappa"] < 1e-8:
                direction = z[j] / np.linalg.norm(z[j], axis=1)[:, None]
            else:
                direction = vonmises_fisher.rvs(
                    np.array(c["mu"]), c["kappa"], size=len(j), random_state=rng
                )
            r = np.sqrt(rng.gamma(c["alpha"], c["theta"], size=len(j)))
            z[j] = np.array(c["center"]) + direction * r[:, None]
        return z

    def logpdf(self, z):
        p = self.parameters
        lp = targets(z)
        tail = lp - log_ndtr(-self.projected)
        tail[z @ self.direction < p["threshold"]] = -np.inf
        b = (z[:, 0] - p["wind_mean"]) / p["wind_sd"]
        broad = standard_logpdf(z[:, 1:]) - 0.5 * b * b - LOG_SQRT_2PI - np.log(p["wind_sd"])
        old = logsumexp(np.column_stack([lp, tail, broad]) + np.log(self.old), axis=1)
        equal = logsumexp(lp, axis=1) - np.log(3.0)
        radial = []
        nu = D / 2.0 - 1.0
        for c in self.parts:
            vec = z - np.array(c["center"])
            r2 = np.einsum("ij,ij->i", vec, vec)
            if np.any(r2 <= 0):
                raise ValueError("Reference radial center has no unique angular coordinate.")
            a, scale, k = c["alpha"], c["theta"], c["kappa"]
            log_g = (a - 1.0) * np.log(r2) - r2 / scale - gammaln(a) - a * np.log(scale)
            if k < 1e-8:
                log_u = gammaln(D / 2.0) - np.log(2.0) - D / 2.0 * np.log(np.pi)
            else:
                log_u = (
                    nu * np.log(k)
                    - D * LOG_SQRT_2PI
                    - np.log(ive(nu, k))
                    - k
                    + k * (vec @ np.array(c["mu"])) / np.sqrt(r2)
                )
            radial.append(log_g + log_u + np.log(2.0) - nu * np.log(r2) + np.log(c["mass"]))
        fitted = logsumexp(np.column_stack(radial), axis=1)
        return logsumexp(np.column_stack([old, equal, fitted]) + np.log(self.mixture), axis=1)

    def weights(self, z):
        return np.exp(targets(z) - self.logpdf(z)[:, None])
