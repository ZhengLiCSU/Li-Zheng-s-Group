from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy.special import logsumexp

Array = np.ndarray
from scipy.special import gammaln, ive
from scipy.stats import vonmises_fisher


def normal_logpdf(z):
    z = np.asarray(z, float)
    return -0.5 * (z.shape[1] * np.log(2 * np.pi) + np.sum(z * z, axis=1))


def log_vmf_constant(d, kappa):
    if kappa < 1e-07:
        return gammaln(d / 2) - np.log(2) - d / 2 * np.log(np.pi)
    b = ive(d / 2 - 1, kappa)
    if not np.isfinite(b) or b <= 0:
        raise FloatingPointError("Bessel normalization failed")
    return (d / 2 - 1) * np.log(kappa) - d / 2 * np.log(2 * np.pi) - np.log(b) - kappa


@dataclass
class VMFNM:
    mu: np.ndarray
    kappa: np.ndarray
    shape: np.ndarray
    omega: np.ndarray
    mixing: np.ndarray
    epsilon: float = 0.1

    def __post_init__(self):
        for name in ("mu", "kappa", "shape", "omega", "mixing"):
            x = np.array(getattr(self, name), dtype=float, copy=True)
            if not np.isfinite(x).all():
                raise ValueError("nonfinite parameters")
            x.setflags(write=False)
            setattr(self, name, x)
        if self.mu.ndim != 2 or self.mu.shape[1] < 2:
            raise ValueError("dimension >= 2 required")
        k = len(self.mu)
        if k < 1 or any(
            (
                getattr(self, n).shape != (k,)
                for n in ("kappa", "shape", "omega", "mixing")
            )
        ):
            raise ValueError("parameter shapes do not match")
        if not np.allclose(np.linalg.norm(self.mu, axis=1), 1, rtol=0, atol=1e-10):
            raise ValueError("mu must be unit")
        if (
            np.any(self.kappa < 0)
            or np.any(self.shape <= 0)
            or np.any(self.omega <= 0)
            or np.any(self.mixing <= 0)
        ):
            raise ValueError("invalid distribution parameters")
        if (
            not np.isclose(self.mixing.sum(), 1, rtol=0, atol=1e-12)
            or not 0 <= self.epsilon < 1
        ):
            raise ValueError("invalid mixture probabilities")

    @property
    def dimension(self):
        return self.mu.shape[1]

    @property
    def weight_bound(self):
        return 1 / self.epsilon if self.epsilon else float("inf")

    @classmethod
    def nominal(cls, d, epsilon=0.1):
        mu = np.zeros((1, d))
        mu[0, 0] = 1
        return cls(
            mu,
            np.array([0.0]),
            np.array([d / 2]),
            np.array([float(d)]),
            np.array([1.0]),
            epsilon,
        )

    def state(self):
        return {
            **{
                n: getattr(self, n).tolist()
                for n in ("mu", "kappa", "shape", "omega", "mixing")
            },
            "epsilon": self.epsilon,
        }

    def _points(self, z):
        z = np.asarray(z, float)
        if z.ndim != 2 or z.shape[1] != self.dimension or (not np.isfinite(z).all()):
            raise ValueError("invalid points")
        return z

    def component_logpdf(self, z):
        z = self._points(z)
        r = np.linalg.norm(z, axis=1)
        if np.any(r == 0):
            raise ValueError(
                "zero-radius polar coordinate is undefined; probability zero"
            )
        u = z / r[:, None]
        d = self.dimension
        out = []
        for mu, k, m, om in zip(self.mu, self.kappa, self.shape, self.omega):
            out.append(
                log_vmf_constant(d, k)
                + k * (u @ mu)
                + np.log(2)
                + m * np.log(m / om)
                - gammaln(m)
                + (2 * m - d) * np.log(r)
                - m * r * r / om
            )
        return np.column_stack(out)

    def logpdf(self, z):
        z = self._points(z)
        base = logsumexp(self.component_logpdf(z) + np.log(self.mixing), axis=1)
        if self.epsilon == 0:
            return base
        return np.logaddexp(
            np.log1p(-self.epsilon) + base, np.log(self.epsilon) + normal_logpdf(z)
        )

    def log_target(self, z):
        return normal_logpdf(self._points(z))

    def importance_weights(self, z):
        w = np.exp(self.log_target(z) - self.logpdf(z))
        if (
            not np.isfinite(w).all()
            or np.any(w <= 0)
            or np.any(w > self.weight_bound * (1 + 1e-10))
        ):
            raise FloatingPointError("invalid raw likelihood ratios")
        return w

    def sample(self, n, rng):
        if isinstance(n, bool) or int(n) != n or n < 1:
            raise ValueError("positive integer n required")
        ids = rng.choice(
            len(self.mu) + 1,
            int(n),
            p=np.r_[self.epsilon, (1 - self.epsilon) * self.mixing],
        )
        out = np.empty((int(n), self.dimension))
        for k in range(len(self.mu) + 1):
            mask = ids == k
            count = int(mask.sum())
            if not count:
                continue
            if k == 0:
                out[mask] = rng.standard_normal((count, self.dimension))
                continue
            j = k - 1
            if self.kappa[j] < 1e-07:
                direction = rng.standard_normal((count, self.dimension))
                direction /= np.linalg.norm(direction, axis=1)[:, None]
            else:
                direction = (
                    vonmises_fisher(self.mu[j], self.kappa[j])
                    .rvs(count, random_state=rng)
                    .reshape(count, -1)
                )
            radius = np.sqrt(
                rng.gamma(self.shape[j], self.omega[j] / self.shape[j], count)
            )
            out[mask] = radius[:, None] * direction
        return out
