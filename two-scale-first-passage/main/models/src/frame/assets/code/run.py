import os

for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[k] = "1"
from pathlib import Path
import numpy as np

L = Path(__file__).resolve().parents[1]
from residual import Net, Plane, peaks


def save(path, **kwargs):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **kwargs)
    os.replace(tmp, path)
