from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Optional
from scipy.special import logsumexp

Array = np.ndarray


def _finite_array(x, name: str, ndim: Optional[int] = None) -> Array:
    a = np.asarray(x, dtype=float)
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _normal_logpdf(z: Array, mean: Array, scale: Array) -> Array:
    z = np.asarray(z, dtype=float)
    return -0.5 * np.sum(
        ((z - mean) / scale) ** 2 + 2.0 * np.log(scale) + np.log(2.0 * np.pi), axis=-1
    )


@dataclass(frozen=True)
class DefensiveGaussianMixture:
    weights: Array
    means: Array
    scales: Array
    epsilon: float = 0.1

    def __post_init__(self):
        w = _finite_array(self.weights, "weights", 1)
        m = _finite_array(self.means, "means", 2)
        s = _finite_array(self.scales, "scales", 2)
        if len(w) == 0 or m.shape[0] != len(w) or s.shape != m.shape:
            raise ValueError("weights, means and scales have incompatible shapes")
        if np.any(w < 0) or float(w.sum()) <= 0:
            raise ValueError("non-nominal weights must be nonnegative and nonzero")
        if np.any(s <= 0):
            raise ValueError("all diagonal scales must be positive")
        if not 0 < float(self.epsilon) <= 1:
            raise ValueError("epsilon must lie in (0,1]")
        wn = (w / w.sum()).copy()
        mn = m.copy()
        sn = s.copy()
        wn.setflags(write=False)
        mn.setflags(write=False)
        sn.setflags(write=False)
        object.__setattr__(self, "weights", wn)
        object.__setattr__(self, "means", mn)
        object.__setattr__(self, "scales", sn)
        object.__setattr__(self, "epsilon", float(self.epsilon))

    @property
    def dimension(self) -> int:
        return int(self.means.shape[1])

    @property
    def n_components(self) -> int:
        return int(self.means.shape[0])

    @property
    def weight_bound(self) -> float:
        return 1.0 / self.epsilon

    def log_target(self, z: Array) -> Array:
        z = _finite_array(z, "z")
        if z.ndim != 2 or z.shape[1] != self.dimension:
            raise ValueError(f"z must have shape [N,{self.dimension}]")
        return _normal_logpdf(z, np.zeros(self.dimension), np.ones(self.dimension))

    def logpdf(self, z: Array) -> Array:
        z = _finite_array(z, "z")
        if z.ndim != 2 or z.shape[1] != self.dimension:
            raise ValueError(f"z must have shape [N,{self.dimension}]")
        logs = [
            _normal_logpdf(z, np.zeros(self.dimension), np.ones(self.dimension))
            + np.log(self.epsilon)
        ]
        for wk, mk, sk in zip(self.weights, self.means, self.scales):
            if wk <= 0:
                continue
            logs.append(
                _normal_logpdf(z, mk, sk) + np.log1p(-self.epsilon) + np.log(wk)
            )
        return logsumexp(np.stack(logs, axis=0), axis=0)

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        if int(n) < 1:
            raise ValueError("n must be positive")
        n = int(n)
        nominal = rng.random(n) < self.epsilon
        comp = rng.choice(self.n_components, size=n, p=self.weights)
        out = np.empty((n, self.dimension), dtype=float)
        out[nominal] = rng.normal(size=(int(nominal.sum()), self.dimension))
        for k in range(self.n_components):
            take = ~nominal & (comp == k)
            if np.any(take):
                out[take] = self.means[k] + self.scales[k] * rng.normal(
                    size=(int(take.sum()), self.dimension)
                )
        return out
