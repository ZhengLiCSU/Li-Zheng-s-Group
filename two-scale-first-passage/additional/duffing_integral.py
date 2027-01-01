"""Paired Duffing comparison for Eqs. (44), (A.6) and (A.7).

Run with Python and NumPy. The coarse increment differs by candidate count,
but is common to both HF budgets. All response samples and weights are paired.
"""

from pathlib import Path
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
import numpy as np

root = Path(__file__).resolve().parent


def risks():
    """Conditional squared errors on the 4096 independent design groups."""
    with (
        np.load(root.parent / "main/models/records/duffing.npz") as groups,
        np.load(root / "increments.npz") as inc,
    ):
        reference = groups["reference"]
        scale = reference.mean(axis=0)
        np.testing.assert_array_equal(scale, inc["anchor"])
        np.testing.assert_array_equal(inc["j"], np.arange(4096))

        # Index 1 denotes selective refinement. Keep both HF budgets.
        centered = groups["tbar"][:, :, 1] / scale - 1
        change = inc["Z"] / scale
        n = groups["n"][:, :, 1]
        probes = groups["probes"][:, :, 1]
        assert np.all(n == [2048, 4096, 8192]) and np.all(probes == 8192)
        amplitude = groups["s2"][:, :, 1] * (1 / n - 1 / probes)[:, :, None] / scale**2
        selection = groups["H"][:, :, 1] / scale**2
        shared = amplitude[:, :, None, :] + selection
        errors = np.stack([centered - change, centered], axis=-1)
        mse = errors[:, :, None, :, :] ** 2 + shared[..., None]
        assert mse.shape == (4096, 3, 2, 3, 2) and mse.min() > -1e-16
        return mse, errors, reference / scale - 1


def compare(repeats=50000):
    mse, error, reference = risks()
    # Equal weights for the three candidate counts, two budgets and three limits.
    grouped = mse.mean(axis=(1, 2))
    mean_error = error.mean(axis=1)
    rrmse = 100 * np.sqrt(grouped.mean(axis=(0, 1)))
    reduction = 100 * (1 - rrmse[1] / rrmse[0])
    n, nr = len(mse), len(reference)
    gen = np.random.default_rng(74499821)
    samples = []
    for first in range(0, repeats, 200):
        k = min(repeats - first, 200)
        # Both designs use the same groups. Resample the reference separately.
        weights = gen.multinomial(n, np.full(n, 1 / n), size=k) / n
        other = gen.multinomial(nr, np.full(nr, 1 / nr), size=k) / nr
        delta = (other @ reference)[..., None]
        sq = (weights @ grouped.reshape(n, -1)).reshape(k, 3, 2)
        avg = (weights @ mean_error.reshape(n, -1)).reshape(k, 3, 2)
        corrected = ((sq - 2 * delta * avg + delta**2) / (1 + delta) ** 2).mean(axis=1)
        samples.append(100 * (1 - np.sqrt(corrected[:, 1] / corrected[:, 0])))
    interval = np.quantile(np.concatenate(samples), [0.025, 0.975])
    return dict(
        groups=n,
        reference_groups=nr,
        paired_bootstrap_repetitions=repeats,
        without_increment_rrmse_pct=float(rrmse[0]),
        with_increment_rrmse_pct=float(rrmse[1]),
        relative_reduction_pct=float(reduction),
        paired_95_pct=interval.tolist(),
    )


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
