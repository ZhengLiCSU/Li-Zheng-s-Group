"""Gaussian mixture sampling by entry into an excursion component (Algorithm 1)."""

from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from forest import Forest, average_overlap, components, orient, sign_pair


class Proposal:
    """A protected mixture of phase-aligned forests for the Duffing oscillator."""

    def __init__(self, banks, levels, gaussian, protection, forests, weights):
        self.banks = banks
        self.levels = levels
        self.width = levels[1] - levels[0]
        self.mean, self.scale = gaussian
        self.nominal, self.shifted = protection
        self.free = 1.0 - sum(protection)
        self.forests = forests
        self.weights = np.asarray(weights)
        if not (self.nominal > 0 and self.shifted >= 0 and self.free > 0):
            raise ValueError("Invalid protective masses.")
        if (len(weights) != len(forests) or np.any(self.weights < 0)
                or not np.isclose(self.weights.sum(), 1.0, rtol=1e-10)):
            raise ValueError("Forest weights must form a probability vector.")
        if self.width <= 0 or not np.allclose(np.diff(levels), self.width):
            raise ValueError("The auxiliary bands must be equally spaced.")

    @classmethod
    def load(cls):
        """Read the fitted directions and mixture coefficients of Section 4.1."""
        path = Path(__file__).with_name("data") / "proposal.npz"
        with np.load(path, allow_pickle=False) as data:
            directions = data["directions"]
            reversed_sign = directions.copy()
            reversed_sign[:, :, 3:] *= -1
            banks = np.concatenate((directions, reversed_sign), axis=1)
            forests = [
                Forest(int(g), int(j), edge, mass)
                for (g, j), edge, mass in zip(
                    data["components"], data["edges"], data["masses"]
                )
            ]
            return cls(banks, data["levels"], data["gaussian"], data["protection"],
                       forests, data["weights"])

    @cached_property
    def signed_forests(self):
        result = []
        for forest, weight in zip(self.forests, self.weights):
            pair = sign_pair(forest, self.banks.shape[1])
            result.extend((member, weight / len(pair)) for member in pair)
        return result

    def factors(self, z):
        """Standardized coordinates, fixed part and Gaussian multiplier in Eq. (29)."""
        x = (z - self.mean) / self.scale
        fixed = self.nominal + self.shifted * np.exp(3 * z[:, 2] - 4.5)
        exponent = 0.5 * (np.sum(z * z, axis=1) - np.sum(x * x, axis=1))
        return x, fixed, self.free * np.exp(exponent - np.log(self.scale).sum())

    def likelihood(self, z):
        """Evaluate q/phi by summing the masses of active components."""
        x, fixed, factor = self.factors(z)
        density = np.zeros(len(z))
        for group, directions in enumerate(self.banks):
            bands = {}
            for forest, w in self.signed_forests:
                if forest.group == group:
                    bands.setdefault(forest.band, []).append((forest.edges, w / forest.mass))
            if not bands:
                continue
            for start in range(0, len(x), 2048):
                sl = slice(start, start + 2048)
                projection = x[sl] @ directions.T
                peak = projection.max(axis=1)
                for j, terms in bands.items():
                    lower = self.levels[j] - 0.5 * self.width
                    rows = peak > lower
                    if not rows.any():
                        continue
                    active = np.clip((projection[rows] - lower) / self.width, 0, 1)
                    for edges, weight in terms:
                        density[sl][rows] += weight * components(active, edges)
        return fixed + factor * density

    @cached_property
    def entries(self):
        """Probability and orthonormal coordinates for each entry vertex."""
        records = []
        for forest, weight in self.signed_forests:
            child = self.banks[forest.group]
            parent = orient(len(child), forest.edges)
            linked = parent >= 0
            rho = np.sum(child * child[parent], axis=1)
            rho[~linked] = 0
            lower = self.levels[forest.band] - self.width / 2
            mass = (average_overlap(1.0, lower, self.width)
                    - linked * average_overlap(rho, lower, self.width))
            if (np.any(mass <= 0) or np.any(abs(rho) >= 1)
                    or abs(mass.sum() - forest.mass) > 1e-8 * forest.mass):
                raise ArithmeticError("Inconsistent Gaussian entry probabilities.")
            sigma = np.sqrt(1.0 - rho**2)
            orthogonal = (child[parent] - rho[:, None] * child) / sigma[:, None]
            orthogonal[~linked] = 0.0
            records.append((weight * mass / forest.mass, rho, sigma, linked,
                            np.full(len(child), lower), child, orthogonal))
        p, *geometry = (np.concatenate(parts) for parts in zip(*records))
        return (p / p.sum(), *geometry)

    def draw(self, count, rng):
        """Draw inputs and return their nominal-to-mixture density ratios."""
        p, rho, sigma, linked, lower, direction, orthogonal = self.entries
        z = rng.standard_normal((count, len(self.mean)))
        u = rng.random(count)
        z[(u >= self.nominal) & (u < self.nominal + self.shifted), 2] += 3
        rows = np.flatnonzero(u >= self.nominal + self.shifted)
        entry = rng.choice(len(p), len(rows), p=p)
        lo = lower[entry]
        tail = ndtr(-lo)
        x, y = np.empty((2, len(rows)))

        # Condition on an active vertex and an inactive parent. Rejected trials
        # resample the level too, keeping the selected entry vertex fixed.
        pending = np.arange(len(rows))
        while len(pending):
            n = len(pending)
            c = lo[pending] + self.width * rng.random(n)
            x[pending] = -ndtri(np.maximum(2.0**-54, rng.random(n)) * tail[pending])
            y[pending] = rng.standard_normal(n)
            j = entry[pending]
            parent = rho[j] * x[pending] + sigma[j] * y[pending]
            pending = pending[(x[pending] < c) | (linked[j] & (parent >= c))]

        for start in range(0, len(rows), 2048):
            sl = slice(start, start + 2048)
            original = z[rows[sl]]
            e = direction[entry[sl]]
            f = orthogonal[entry[sl]]
            dx = x[sl] - np.einsum("ij,ij->i", original, e)
            dy = y[sl] - np.einsum("ij,ij->i", original, f)
            sample = original + dx[:, None] * e + dy[:, None] * f
            z[rows[sl]] = sample * self.scale + self.mean
        return z, 1.0 / self.likelihood(z)
