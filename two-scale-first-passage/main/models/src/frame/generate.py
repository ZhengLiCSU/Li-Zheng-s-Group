from pathlib import Path
import os, sys

D = Path(__file__).resolve().parent
for k in [
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(D / "cacheHF")
sys.path.insert(0, str(D / "assets" / "code"))
from run import Plane, peaks, save
from fine import FineNet
import numpy as np


def signals(l, u):
    out = []
    for k in (0, 1):
        if k == 0:
            a = np.diff(u, axis=0, prepend=0.0) / 0.0072
            b = np.diff(l, axis=0, prepend=0.0) / 0.0072
        else:
            a = u[-1:] / 0.1
            b = l[-1:] / 0.1
        i, j = np.unravel_index(np.abs(a).argmax(), a.shape)
        sg = np.sign(a[i, j])
        r = a[i] * sg
        d = r - b[i] * sg
        out.append(
            [
                r[j],
                i,
                j,
                sg,
                d[j],
                np.abs(d).max(),
                np.std(d),
                np.max(abs(b)),
                r[j] - r[max(0, j - 2)],
                r[j] - r[max(j - 1, 0)],
                np.std(r),
            ]
        )
    return np.array(out)
