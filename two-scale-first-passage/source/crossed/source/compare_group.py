"""Run one paired physical calculation before accessing the archived outcomes."""

import argparse
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import numpy as np
from evaluate import run, data, H, NTEST


def compare(n, r, index):
    if not 0 <= index < NTEST:
        raise ValueError("Invalid group index")
    run(n, r, "test", index, 1, index + 1)
    b = data(n, r, "paired", index)
    path = Path(__file__).resolve().parents[1] / "records" / f"S{n}R{r}" / "groups.npz"
    with np.load(path) as a:
        for h in H:
            np.testing.assert_array_equal(b["idx" + str(h)], a["id" + str(h)][index])
            for tag in ["obs", "pi", "phat"]:
                np.testing.assert_allclose(
                    b[tag + str(h)], a[tag + str(h)][index], atol=1.0e-8, rtol=1.0e-7
                )
        for k in ["corr", "p", "adjust", "initial", "mid", "aux"]:
            np.testing.assert_allclose(b[k], a[k][index], atol=1.0e-12, rtol=1.0e-7)
        err = np.max(np.abs(b["p"] - a["p"][index]))
        print(
            f"{n} stories, rank {r}, group {index}. Maximum absolute probability difference {err:.4g}."
        )
        for j, h in enumerate(H):
            print(h, "HF, two scales (50, 45, 40 m/s)", b["p"][j, 3])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("setting", choices=["30-1", "30-3", "45-1", "45-3"])
    p.add_argument("--group", type=int, default=0)
    a = p.parse_args()
    compare(*map(int, a.setting.split("-")), a.group)
