"""First-passage response of a Duffing oscillator over ten seconds."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np


LIMITS = np.array([3.2236700979427866, 4.273608477395948, 5.066970571196411])
STEPS = np.array([320, 640, 1280, 5120])
SIZES = np.array([65536, 16384, 4096, 64])
WINDOW = np.array([0.140, 0.024, 0.0011])


@lru_cache(maxsize=4)
def _basis(steps):
    """Evaluate the tapered harmonics at RK4 nodes and midpoints."""
    t = np.linspace(0.0, 10.0, 2 * steps + 1)
    angle = 2 * np.pi * np.outer(t, np.linspace(0.5, 2.1, 8))
    harmonics = np.column_stack((np.sin(angle), np.cos(angle)))
    return harmonics * np.sin(np.pi * t[:, None] / 10.0) ** 2


def _integrate(z, steps):
    """Return the two normalized peaks and the time of the velocity peak."""
    h = 10.0 / steps
    stride = max(1, steps // 640)
    stiffness = (2 * np.pi * 1.1) ** 2 * np.exp(0.12 * z[:, 0])
    damping = 2 * 0.04 * 2 * np.pi * 1.1 * np.exp(0.15 * z[:, 1])
    scale = 0.35 / 0.055 / np.sqrt(8) * np.exp(0.45 * z[:, 2])
    coeff = np.ascontiguousarray(z[:, 3:].T * scale)
    basis = _basis(steps)

    # In these coordinates u is displacement divided by its 0.055 m capacity.
    def acceleration(u, v, force):
        return force - damping * v - stiffness * u * (1.0 + 0.70 * u * u)

    u, v, peak_u, peak_v, time_v = np.zeros((5, len(z)))
    # Stream the forcing in blocks so the full set of histories is never stored.
    for start in range(0, steps, 64):
        nodes = basis[2 * start : 2 * (start + 64) + 1]
        force = np.einsum("ta,an->tn", nodes, coeff)
        for i in range(64):
            f0, fm, f1 = force[2 * i : 2 * i + 3]
            a1 = acceleration(u, v, f0)
            v2 = v + h * a1 * 0.5
            a2 = acceleration(u + h * v * 0.5, v2, fm)
            v3 = v + h * a2 * 0.5
            a3 = acceleration(u + h * v2 * 0.5, v3, fm)
            v4 = v + h * a3
            a4 = acceleration(u + h * v3, v4, f1)
            u = u + h * (v + 2 * v2 + 2 * v3 + v4) / 6
            v = v + h * (a1 + 2 * a2 + 2 * a3 + a4) / 6

            step = start + i + 1
            if step % stride == 0:
                speed = np.abs(v) * (0.055 / 0.38)
                time_v[speed > peak_v] = step
                np.maximum(peak_v, speed, out=peak_v)
                np.maximum(peak_u, np.abs(u), out=peak_u)

    if not (np.isfinite(peak_u).all() and np.isfinite(peak_v).all()):
        raise FloatingPointError("The Duffing integration produced a nonfinite peak.")
    return peak_u, peak_v, time_v / steps


def _observations(z, level):
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] != 19 or not np.isfinite(z).all():
        raise ValueError("Expected a finite input array of shape (n, 19).")
    if not isinstance(level, (int, np.integer)) or level not in range(4):
        raise ValueError("The resolution level must be 0, 1, 2 or 3.")
    peaks = np.empty((3, len(z)))
    for start in range(0, len(z), 16384):
        batch = slice(start, start + 16384)
        peaks[:, batch] = _integrate(z[batch], int(STEPS[level]))

    displacement, speed, time = peaks
    raw = np.maximum(displacement, speed)
    if level == 3:
        return raw, None
    if np.any(raw <= 0):
        raise ValueError("The log-peak feature requires nonzero excitation.")
    features = np.column_stack(
        (displacement, speed, time, raw, raw * raw, np.log(raw), z[:, :3])
    )
    return raw, features


@lru_cache(maxsize=1)
def _networks():
    path = Path(__file__).with_name("data") / "network.json"
    weights = np.asarray(json.loads(path.read_text(encoding="ascii")), dtype=float)
    if weights.shape != (3, 722) or not np.isfinite(weights).all():
        raise ValueError("Expected three networks with 722 finite parameters each.")
    return weights


def _hidden(features, mean, std, weights, bias):
    inputs = np.clip((features - mean) / std, -6.0, 6.0)
    return np.tanh(inputs @ weights + bias)


def response(z, level):
    """Return (predicted_peak, raw_peak) as two vectors of length n.

    Each row of z contains three Gaussian coordinates for stiffness, damping
    and load amplitude, followed by eight sine and eight cosine coefficients.
    Level 0 observes 320 intervals. Levels 1 to 3 observe 640 intervals each,
    with one, two and eight RK4 steps per interval, respectively. At level 3
    both outputs equal the high-fidelity peak.
    """
    raw, features = _observations(z, level)
    if level == 3:
        return raw, raw
    params = _networks()[level]
    mean, std, weights, bias, output = np.split(params, [9, 18, 594, 658])
    hidden = _hidden(features, mean, std, weights.reshape(9, 64), bias)
    bound = 0.1 * WINDOW[level]
    return raw + np.clip(hidden @ output, -bound, bound), raw


def fit_network(z, level, target):
    """Fit one residual network from paired inputs and high-fidelity peaks.

    Return a parameter vector in the same order as one row of network.json.
    The supplied networks use a common set of 256 training inputs. Calling
    this function does not change the networks used by response().
    """
    raw, features = _observations(z, level)
    if features is None:
        raise ValueError("Only levels 0, 1 and 2 use a network.")
    target = np.asarray(target, dtype=float)
    if target.shape != raw.shape or not np.isfinite(target).all() or len(raw) < 2:
        raise ValueError("Provide one finite target per input and at least two inputs.")
    mean, std = features.mean(axis=0), features.std(axis=0)
    if np.any(std == 0):
        raise ValueError("All training features must have positive variance.")
    rng = np.random.default_rng([61872, level])
    weights = rng.normal(size=(9, 64)) / np.sqrt(9)
    bias = rng.normal(size=64) * 0.5
    hidden = _hidden(features, mean, std, weights, bias)
    output = np.linalg.solve(
        hidden.T @ hidden + 10 * np.eye(64), hidden.T @ (target - raw)
    )
    return np.concatenate((mean, std, weights.ravel(), bias, output))
