"""Recompute an independent batch of 1024 nonlinear IS responses without controls."""

from pathlib import Path
import os
import argparse

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from blocks import generate, data, NREF


def compare(n, r, j):
    if not 0 <= j < NREF:
        raise ValueError("Invalid reference group index")
    generate(n, r, "ref", j)
    d = data(n, r, "ref", j)
    path = Path(__file__).resolve().parents[1] / "records" / f"S{n}R{r}" / "reference.npz"
    with np.load(path) as b:
        np.testing.assert_allclose(d["hf"], b["peak"][j], atol=1.0e-9, rtol=1.0e-8)
        np.testing.assert_allclose(d["w"], b["w"][j], atol=1.0e-14, rtol=1.0e-8)
        y = b["peak"][j].max(1) >= 1.0
        np.testing.assert_array_equal(y, d["hf"].max(1) >= 1.0)
        if "first" in b.files:
            np.testing.assert_array_equal(b["first"][j], d["first"])
        ref = y @ b["w"][j] / len(y)
        estimate = d["V"].mean(0)
        np.testing.assert_allclose(ref, estimate, atol=1.0e-12, rtol=1.0e-8)
        print(
            n,
            r,
            "Independent direct IS batch",
            j,
            "Mean",
            estimate,
            "Maximum absolute difference",
            abs(ref - estimate).max(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=["30-1", "30-3", "45-1", "45-3"])
    parser.add_argument("--group", type=int, default=0)
    a = parser.parse_args()
    compare(*map(int, a.setting.split("-")), a.group)
