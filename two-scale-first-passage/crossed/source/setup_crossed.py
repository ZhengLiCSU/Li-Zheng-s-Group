"""Restore fitted inputs; regenerate the operators for one or both structures."""

from pathlib import Path
import argparse
import os
import shutil
import hashlib

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
from tangent import build, check, OD
from sampling import cell

root = Path(__file__).resolve().parent
models = root.parents[1] / "main" / "models" / "src" / "frame" / "assets"


def install(source, target):
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing {source}. Extract the main package with --models first."
        )
    digest = lambda path: hashlib.sha256(path.read_bytes()).digest()
    if not target.exists():
        shutil.copyfile(source, target)
    if digest(source) != digest(target):
        raise FileExistsError(
            f"Different file already exists at {target}. Use a new directory."
        )


def prepare(n, fit):
    if n == 45:
        for sub, name in (("data", "lf100.npz"), ("verification", "array100.npz")):
            install(models / sub / name, root / name)
    if not (OD / f"lin{n}_3.npz").is_file():
        build(n)
    check(n)
    if not fit:
        for r in [1, 3]:
            dest = cell(n, r)
            records = root.parent / "records" / dest.name
            for a in (
                "environment",
                "fit",
                "signed",
                "calibration",
                "cos",
                "gauss",
                "netcheck",
                "calibration_inputs",
            ):
                install(records / (a + ".npz"), dest / (a + ".npz"))
    print("Prepared", n, "stories", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stories", type=int, choices=[30, 45], nargs="+", default=[30, 45])
    p.add_argument(
        "--refit",
        action="store_true",
        help="Build operators only; fit independently in a clean workspace.",
    )
    a = p.parse_args()
    for n in a.stories:
        prepare(n, a.refit)
