from __future__ import annotations
import numpy as np
import torch
from torch import nn
from copy import deepcopy

Array = np.ndarray
_LOG_2PI = float(np.log(2 * np.pi))


def _samples(z: Array, dimension: int | None = None) -> Array:
    out = np.asarray(z, dtype=np.float64)
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        raise ValueError("z must have shape [N, dimension] with N, dimension > 0")
    if dimension is not None and out.shape[1] != dimension:
        raise ValueError(f"z must have shape [N, {dimension}]")
    if not np.isfinite(out).all():
        raise ValueError("z must contain only finite values")
    return out


class AffineCoupling(nn.Module):
    def __init__(
        self,
        dimension: int,
        mask: Array,
        hidden_features: int = 32,
        max_log_scale: float = 1.5,
    ) -> None:
        super().__init__()
        if dimension < 1 or hidden_features < 1 or max_log_scale <= 0:
            raise ValueError("invalid coupling dimensions or scale bound")
        mask_array = np.asarray(mask, dtype=np.float64)
        if mask_array.shape != (dimension,) or not np.isin(mask_array, [0, 1]).all():
            raise ValueError("mask must have one binary entry per dimension")
        self.register_buffer("mask", torch.from_numpy(mask_array.copy()))
        self.max_log_scale = float(max_log_scale)
        self.network = nn.Sequential(
            nn.Linear(dimension, hidden_features),
            nn.Tanh(),
            nn.Linear(hidden_features, hidden_features),
            nn.Tanh(),
            nn.Linear(hidden_features, 2 * dimension),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def _shift_log_scale(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shift, raw_scale = self.network(x * self.mask).chunk(2, dim=-1)
        active = 1.0 - self.mask
        return (shift * active, self.max_log_scale * torch.tanh(raw_scale) * active)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shift, log_scale = self._shift_log_scale(x)
        y = x * self.mask + (1.0 - self.mask) * (x * torch.exp(log_scale) + shift)
        return (y, log_scale.sum(dim=-1))

    def inverse(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shift, log_scale = self._shift_log_scale(y)
        x = y * self.mask + (1.0 - self.mask) * (y - shift) * torch.exp(-log_scale)
        return (x, -log_scale.sum(dim=-1))


class _PermutedCoupling(nn.Module):
    def __init__(
        self,
        dimension: int,
        permutation: Array,
        mask: Array,
        hidden_features: int,
        max_log_scale: float,
    ) -> None:
        super().__init__()
        perm = np.asarray(permutation, dtype=np.int64)
        if sorted(perm.tolist()) != list(range(dimension)):
            raise ValueError("permutation must contain every coordinate exactly once")
        self.register_buffer("permutation", torch.from_numpy(perm.copy()))
        self.register_buffer(
            "inverse_permutation", torch.from_numpy(np.argsort(perm).copy())
        )
        self.coupling = AffineCoupling(dimension, mask, hidden_features, max_log_scale)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y, logdet = self.coupling(x[:, self.permutation])
        return (y[:, self.inverse_permutation], logdet)

    def inverse(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, logdet = self.coupling.inverse(y[:, self.permutation])
        return (x[:, self.inverse_permutation], logdet)


class RealNVPFlow(nn.Module):
    def __init__(
        self,
        dimension: int,
        n_layers: int = 4,
        hidden_features: int = 32,
        max_log_scale: float = 1.5,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if dimension < 1 or n_layers < 0:
            raise ValueError("dimension must be positive and n_layers nonnegative")
        self.dimension = int(dimension)
        rng = np.random.default_rng(seed)
        blocks = []
        for layer in range(n_layers):
            mask = np.zeros(dimension, dtype=np.float64)
            mask[(np.arange(dimension) + layer) % 2 == 0] = 1.0
            if dimension == 1:
                mask[:] = 1.0
            blocks.append(
                _PermutedCoupling(
                    dimension,
                    rng.permutation(dimension),
                    mask,
                    hidden_features,
                    max_log_scale,
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logdet = x.new_zeros(x.shape[0])
        for block in self.blocks:
            x, change = block(x)
            logdet = logdet + change
        return (x, logdet)

    def inverse(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logdet = y.new_zeros(y.shape[0])
        for block in reversed(self.blocks):
            y, change = block.inverse(y)
            logdet = logdet + change
        return (y, logdet)


class NeuralImportanceProposal:
    def __init__(
        self,
        flow: RealNVPFlow,
        mean: Array,
        chol: Array,
        epsilon: float,
        config: dict,
        history: dict | None = None,
    ) -> None:
        if not 0.0 < epsilon <= 1.0:
            raise ValueError("epsilon must lie in (0, 1]")
        mean = np.asarray(mean, dtype=np.float64)
        chol = np.asarray(chol, dtype=np.float64)
        if mean.shape != (flow.dimension,) or chol.shape != (
            flow.dimension,
            flow.dimension,
        ):
            raise ValueError("location and Cholesky shapes do not match flow dimension")
        if not np.isfinite(mean).all() or not np.isfinite(chol).all():
            raise ValueError("location and Cholesky factor must be finite")
        if not np.allclose(chol, np.tril(chol)) or np.any(np.diag(chol) <= 0):
            raise ValueError("chol must be lower triangular with positive diagonal")
        self._flow = flow.cpu().double().eval()
        self._flow.requires_grad_(False)
        self._mean = mean.copy()
        self._chol = chol.copy()
        self._mean.setflags(write=False)
        self._chol.setflags(write=False)
        self._logdet_chol = float(np.log(np.diag(self._chol)).sum())
        self.epsilon = float(epsilon)
        self.dimension = flow.dimension
        self.config = deepcopy(config)
        self.history = deepcopy(history) if history is not None else {}

    @property
    def weight_bound(self) -> float:
        return 1.0 / self.epsilon

    def log_target(self, z: Array) -> Array:
        z = _samples(z, self.dimension)
        return -0.5 * (self.dimension * _LOG_2PI + np.sum(z * z, axis=1))

    def _flow_logpdf(self, z: Array) -> Array:
        outputs = []
        mean = torch.from_numpy(self._mean.copy())
        chol = torch.from_numpy(self._chol.copy())
        with torch.no_grad():
            for start in range(0, len(z), 8192):
                physical = torch.from_numpy(
                    np.ascontiguousarray(z[start : start + 8192])
                )
                standardized = torch.linalg.solve_triangular(
                    chol, (physical - mean).T, upper=False
                ).T
                latent, inverse_logdet = self._flow.inverse(standardized)
                log_base = -0.5 * (
                    self.dimension * _LOG_2PI + (latent * latent).sum(dim=1)
                )
                outputs.append((log_base + inverse_logdet - self._logdet_chol).numpy())
        return np.concatenate(outputs)

    def logpdf(self, z: Array) -> Array:
        z = _samples(z, self.dimension)
        nominal = self.log_target(z)
        if self.epsilon == 1.0:
            return nominal
        return np.logaddexp(
            np.log(self.epsilon) + nominal,
            np.log1p(-self.epsilon) + self._flow_logpdf(z),
        )

    def sample(self, n: int, rng: np.random.Generator) -> Array:
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        out = np.empty((n, self.dimension), dtype=np.float64)
        defensive = rng.random(n) < self.epsilon
        out[defensive] = rng.standard_normal((int(defensive.sum()), self.dimension))
        n_flow = int((~defensive).sum())
        if n_flow:
            latent = torch.from_numpy(rng.standard_normal((n_flow, self.dimension)))
            with torch.no_grad():
                standardized, _ = self._flow(latent)
                physical = standardized @ torch.from_numpy(self._chol.copy()).T
                physical = physical + torch.from_numpy(self._mean.copy())
            out[~defensive] = physical.numpy()
        return out
