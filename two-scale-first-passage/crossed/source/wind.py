import numpy as np

DT = 0.05
t = np.arange(401) * DT
FREQ = np.linspace(0.015, 0.30, 16)
basis = (
    np.concatenate(
        [np.sin((2 * np.pi * FREQ[:, None]) * t), np.cos((2 * np.pi * FREQ[:, None]) * t)]
    )
    / 4
)
j = np.arange(45)
height = (j + 0.5) * 3.6
power = 35 * (height / 162) ** 0.18


def forces(z):
    z = np.asarray(z, float)
    if z.ndim == 1:
        z = z[None, :]
    amp = z[:, 6:] @ basis
    U = np.exp(0.12 * z[:, :1]) * power
    intensity = np.clip(0.18 * np.exp(0.1 * z[:, 1:2]), 0.05, 0.45)
    lift = np.clip(0.15 * np.exp(0.15 * z[:, 2:3]), 0.03, 0.45)
    phase = 2 * np.pi * (0.5 + 0.16 * np.tanh(z[:, 5:6]))
    coh = np.exp(-0.12 * (162 - height) / np.maximum(U, 1.0))
    local = coh[:, :, None] * amp[:, None, :] + (1 - coh[:, :, None]) * np.sin(
        2 * np.pi * 0.30 * t + (phase + 0.03 * j)[:, :, None]
    )
    buff = (0.18 * intensity)[:, :, None] * local
    vortex = lift[:, :, None] * np.sin(
        (2 * np.pi * 0.12 / 24 * U)[:, :, None] * t + (phase + 0.015 * j)[:, :, None]
    )
    return (0.5 * 1.225 * 24 * 3.6 * U**2)[:, :, None] * (buff + vortex)


def demand(U):
    return np.stack(
        (
            np.abs(np.diff(U, axis=-2, prepend=0.0)).max(axis=-2) / 0.0072,
            np.abs(U[..., -1, :]) / 0.1,
        ),
        axis=-2,
    )


def rayleigh(z):
    wn = (
        2
        * np.sqrt(1.0e9 / 1.4e6)
        * np.exp(0.01 * z[3])
        * np.sin(np.pi * np.array([1.0, 3.0]) / 182)
    )
    b = 2 * np.clip(0.012 * np.exp(0.1 * z[4]), 0.004, 0.08) / wn.sum()
    return b * wn.prod(), b


def peaks(U):
    return demand(U).max(-1)
