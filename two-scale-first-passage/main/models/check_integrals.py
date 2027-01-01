"""Independently integrate the direction law and two sets of Duffing profiles."""

import json
import os
from pathlib import Path
import sys

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
base = Path(__file__).resolve().parent / "src" / "duffing"
sys.path.insert(0, str(base))
os.chdir(base)
import integrals

if __name__ == "__main__":
    print(
        json.dumps(
            dict(radial=integrals.grid_check(), profiles=integrals.profile_check()), indent=2
        )
    )
