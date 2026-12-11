from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Sequence
from scipy.special import logsumexp

Array = np.ndarray


def _finite_vector(values, name: str) -> np.ndarray:
    try:
        out = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite one-dimensional array") from exc
    if out.ndim != 1 or not out.size or (not np.isfinite(out).all()):
        raise ValueError(f"{name} must be a finite one-dimensional array")
    return out


@dataclass(frozen=True)
class DensityMixture:
    proposals: Sequence[object]
    weights: Sequence[float]

    def __post_init__(self) -> None:
        proposals = tuple(self.proposals)
        if not proposals:
            raise ValueError("at least one proposal is required")
        weights = _finite_vector(self.weights, "weights")
        if len(weights) != len(proposals) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("weights must be nonnegative and match the proposal count")
        dimension = int(proposals[0].dimension)
        if dimension < 1 or any((int(p.dimension) != dimension for p in proposals)):
            raise ValueError("all proposals must have the same positive dimension")
        normalized = (weights / weights.sum()).copy()
        normalized.setflags(write=False)
        object.__setattr__(self, "proposals", proposals)
        object.__setattr__(self, "weights", normalized)

    @property
    def dimension(self) -> int:
        return int(self.proposals[0].dimension)

    @property
    def weight_bound(self) -> float:
        lower_density_fraction = 0.0
        for alpha, proposal in zip(self.weights, self.proposals):
            if alpha == 0:
                continue
            bound = getattr(proposal, "weight_bound", None)
            if bound is not None and np.isfinite(bound) and (bound > 0):
                lower_density_fraction += alpha / float(bound)
        return (
            1.0 / lower_density_fraction if lower_density_fraction > 0 else float("inf")
        )

    def _validate_z(self, z) -> np.ndarray:
        coordinates = np.asarray(z, dtype=np.float64)
        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != self.dimension
            or (not np.isfinite(coordinates).all())
        ):
            raise ValueError(f"z must be finite [N,{self.dimension}]")
        return coordinates

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if isinstance(n, (bool, np.bool_)) or int(n) != n or int(n) < 1:
            raise ValueError("n must be a positive integer")
        n = int(n)
        selected = rng.choice(len(self.proposals), size=n, p=self.weights)
        out = np.empty((n, self.dimension), dtype=np.float64)
        for index, proposal in enumerate(self.proposals):
            mask = selected == index
            if np.any(mask):
                draw = self._validate_z(proposal.sample(int(mask.sum()), rng))
                if len(draw) != int(mask.sum()):
                    raise ValueError(
                        "component sample returned the wrong number of draws"
                    )
                out[mask] = draw
        return out

    def logpdf(self, z) -> np.ndarray:
        coordinates = self._validate_z(z)
        terms = []
        for alpha, proposal in zip(self.weights, self.proposals):
            if alpha == 0:
                continue
            log_density = np.asarray(proposal.logpdf(coordinates), dtype=np.float64)
            if log_density.shape != (len(coordinates),) or np.isnan(log_density).any():
                raise ValueError(
                    "component logpdf must return one non-NaN value per draw"
                )
            terms.append(np.log(alpha) + log_density)
        return logsumexp(np.stack(terms), axis=0)

    def log_target(self, z) -> np.ndarray:
        coordinates = self._validate_z(z)
        values = np.asarray(self.proposals[0].log_target(coordinates), dtype=np.float64)
        if values.shape != (len(coordinates),) or not np.isfinite(values).all():
            raise ValueError("component log_target must return finite values")
        for proposal in self.proposals[1:]:
            other = np.asarray(proposal.log_target(coordinates), dtype=np.float64)
            if (
                other.shape != values.shape
                or not np.isfinite(other).all()
                or (not np.allclose(other, values, rtol=1e-12, atol=1e-12))
            ):
                raise ValueError(
                    "mixture components must share the same target density"
                )
        return values

    def log_importance_weights(self, z) -> np.ndarray:
        log_weights = self.log_target(z) - self.logpdf(z)
        bound = self.weight_bound
        if np.isfinite(bound) and np.any(log_weights > np.log(bound) + 2e-10):
            raise FloatingPointError("mixture importance-weight bound was violated")
        return log_weights

    def importance_weights(self, z) -> np.ndarray:
        with np.errstate(over="raise", invalid="raise"):
            try:
                values = np.exp(self.log_importance_weights(z))
            except FloatingPointError as exc:
                raise FloatingPointError(
                    "non-finite mixture importance weights"
                ) from exc
        if not np.isfinite(values).all():
            raise FloatingPointError("non-finite mixture importance weights")
        return values
