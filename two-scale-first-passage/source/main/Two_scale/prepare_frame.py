"""Prepare the operator arrays used by the original steel frame test."""
from pathlib import Path
import os
import sys
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent

def prepare_frame():
    frame = ROOT / "src" / "frame"
    sys.path.insert(0, str(frame))
    import transfer, upper_response
    for model in (transfer, upper_response):
        path = model.L / "operators.npz"
        if not path.exists():
            print("Assembling", path, flush=True)
            with np.load(model.L / "kernel.npz") as data:
                packed = data["Q"], data["H"], data["b"]
            model.factors = lambda: packed
            model.prepare()
        with np.load(path) as data:
            assert data["lin"].shape == (5, 25, 2, 400, 32)
            assert data["det"].shape == (321, 4, 25, 2, 400)
    print("Frame operators are ready.")

if __name__ == "__main__":
    prepare_frame()

