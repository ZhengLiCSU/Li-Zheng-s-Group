from __future__ import annotations
import numpy as np
from scipy.special import logsumexp

Array = np.ndarray
from scipy.linalg import solve_triangular

_LOG_2PI = float(np.log(2 * np.pi))


def _samples(z: Array, dimension: int) -> Array:
    out = np.asarray(z, dtype=np.float64)
    if out.ndim != 2 or out.shape[1] != dimension or (not np.isfinite(out).all()):
        raise ValueError(f"z must be a finite array of shape [N, {dimension}]")
    return out


def _normal_logpdf(z: Array) -> Array:
    return -0.5 * (z.shape[1] * _LOG_2PI + np.einsum("ij,ij->i", z, z))


class PublishedICEProposal:
    def __init__(
        self,
        means: Array,
        covariances: Array,
        mixture_weights: Array,
        defensive_epsilon: float = 0.1,
    ) -> None:
        centers = np.asarray(means, dtype=np.float64)
        covs = np.asarray(covariances, dtype=np.float64)
        weights = np.asarray(mixture_weights, dtype=np.float64)
        if centers.ndim != 2 or centers.shape[0] < 1 or centers.shape[1] < 1:
            raise ValueError("means must have shape [components, dimension]")
        count, dim = centers.shape
        if covs.shape != (count, dim, dim) or weights.shape != (count,):
            raise ValueError("covariances/mixture_weights do not match means")
        if not 0.0 < defensive_epsilon < 1.0:
            raise ValueError("defensive_epsilon must lie strictly between 0 and 1")
        if not (
            np.isfinite(centers).all()
            and np.isfinite(covs).all()
            and np.isfinite(weights).all()
        ):
            raise ValueError("mixture parameters must be finite")
        if np.any(weights <= 0) or weights.sum() <= 0:
            raise ValueError("mixture weights must be strictly positive")
        cholesky = np.stack([np.linalg.cholesky(cov) for cov in covs])
        self.means = centers.copy()
        self.covariances = covs.copy()
        self.mixture_weights = (weights / weights.sum()).copy()
        self.defensive_epsilon = float(defensive_epsilon)
        self.dimension = dim
        self._cholesky = cholesky
        self._logdet = 2.0 * np.log(np.diagonal(cholesky, axis1=1, axis2=2)).sum(axis=1)
        for value in (
            self.means,
            self.covariances,
            self.mixture_weights,
            self._cholesky,
            self._logdet,
        ):
            value.flags.writeable = False

    @property
    def n_components(self) -> int:
        return self.means.shape[0]

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("n must be a nonnegative integer")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        choices = rng.choice(
            self.n_components + 1,
            size=n,
            p=np.r_[
                self.defensive_epsilon,
                (1.0 - self.defensive_epsilon) * self.mixture_weights,
            ],
        )
        out = np.empty((n, self.dimension), dtype=np.float64)
        for component in range(self.n_components + 1):
            selected = choices == component
            count = int(np.count_nonzero(selected))
            if count == 0:
                continue
            normals = rng.standard_normal((count, self.dimension))
            if component == 0:
                out[selected] = normals
            else:
                k = component - 1
                out[selected] = normals @ self._cholesky[k].T + self.means[k]
        return out

    def log_target(self, z: Array) -> Array:
        return _normal_logpdf(_samples(z, self.dimension))

    def logpdf(self, z: Array) -> Array:
        points = _samples(z, self.dimension)
        log_components = np.empty((points.shape[0], self.n_components))
        for k in range(self.n_components):
            standardized = solve_triangular(
                self._cholesky[k],
                (points - self.means[k]).T,
                lower=True,
                check_finite=False,
            ).T
            squared = np.einsum("ij,ij->i", standardized, standardized)
            log_components[:, k] = np.log(self.mixture_weights[k]) - 0.5 * (
                self.dimension * _LOG_2PI + self._logdet[k] + squared
            )
        gm_logpdf = logsumexp(log_components, axis=1)
        return np.logaddexp(
            np.log1p(-self.defensive_epsilon) + gm_logpdf,
            np.log(self.defensive_epsilon) + _normal_logpdf(points),
        )
