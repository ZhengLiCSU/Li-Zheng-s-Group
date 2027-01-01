import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class Grid:
    duration: float = 10.0
    steps: int = 640
    substeps: int = 8
    nonlinearity: float = 0.70


class DuffingOscillator:
    def __init__(self, spec=None):
        self.spec = spec or Grid()
        self.time = np.linspace(0.0, self.spec.duration, self.spec.steps + 1)
        self.capacity = np.array([0.055, 0.38])
        self.modes = 2

    def validate(self, z):
        z = np.asarray(z, dtype=float)
        if z.ndim != 2 or z.shape[1] != 19 or not np.isfinite(z).all():
            raise ValueError("expected finite input coordinates with shape (n, 19)")
        return z

    def forcing(self, z, times):
        omega = 2 * np.pi * np.linspace(0.5, 2.1, 8)
        amplitudes = z[:, 3:]
        signal = (
            amplitudes[:, :8] @ np.sin(omega[:, None] * times)
            + amplitudes[:, 8:] @ np.cos(omega[:, None] * times)
        ) / np.sqrt(8)
        return (
            0.35
            * np.exp(0.45 * z[:, 2, None])
            * signal
            * np.sin(np.pi * times / self.spec.duration) ** 2
        )

    def parameters(self, z):
        return (
            (2 * np.pi * 1.1) ** 2 * np.exp(0.12 * z[:, :1]),
            2 * 0.04 * (2 * np.pi * 1.1) * np.exp(0.15 * z[:, 1]),
        )

    def _rk4(self, z, nonlinear=None, steps=None, substeps=None, _checked=False):
        z = self.validate(z)
        s, n = (self.spec, len(z))
        steps = int(s.steps if steps is None else steps)
        substeps = int(s.substeps if substeps is None else substeps)
        if steps < 1 or substeps < 1:
            raise ValueError("steps and substeps must be positive")
        if nonlinear is None:
            nonlinear = True
        k, c = self.parameters(z)
        if not _checked:
            omega = np.sqrt(np.max(k, axis=1))
            required = np.maximum(
                substeps, np.ceil(s.duration * omega / (1.0 * steps)).astype(int)
            )
            out = np.empty((n, self.modes, len(self.time)), dtype=np.float64)
            for count in np.unique(required):
                selected = required == count
                out[selected] = self._rk4(z[selected], nonlinear, steps, int(count), True)
            return out
        h = s.duration / steps / substeps
        nt = steps * substeps
        fine_t = np.linspace(0, s.duration, 2 * nt + 1)
        load = np.ascontiguousarray(self.forcing(z, fine_t).T)
        k = k[:, 0]
        u, v = (np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64))
        out = np.zeros((n, 2, steps + 1), dtype=np.float64)

        def accel(x, vel, force):
            restoring = k * x
            if nonlinear:
                restoring = restoring * (1 + s.nonlinearity * (x / 0.055) ** 2)
            return force - c * vel - restoring

        for j in range(nt):
            f0, fm, f1 = (load[2 * j], load[2 * j + 1], load[2 * j + 2])
            ku1, kv1 = (v, accel(u, v, f0))
            ku2 = v + h * kv1 / 2
            kv2 = accel(u + h * ku1 / 2, ku2, fm)
            ku3 = v + h * kv2 / 2
            kv3 = accel(u + h * ku2 / 2, ku3, fm)
            ku4 = v + h * kv3
            kv4 = accel(u + h * ku3, ku4, f1)
            u = u + h * (ku1 + 2 * ku2 + 2 * ku3 + ku4) / 6
            v = v + h * (kv1 + 2 * kv2 + 2 * kv3 + kv4) / 6
            if (j + 1) % substeps == 0:
                index = (j + 1) // substeps
                out[:, 0, index], out[:, 1, index] = (u, v)
        coarse = out / self.capacity[None, :, None]
        if steps == s.steps:
            return coarse
        coarse_time = np.linspace(0.0, s.duration, steps + 1)
        index = np.minimum(
            np.searchsorted(coarse_time, self.time, side="right") - 1, steps - 1
        )
        weight = (self.time - coarse_time[index]) / (s.duration / steps)
        return coarse[..., index] * (1 - weight) + coarse[..., index + 1] * weight
