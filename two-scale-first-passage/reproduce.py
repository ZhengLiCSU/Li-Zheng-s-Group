"""Reproduce results in a new temporary directory using only verified local archives."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import argparse
import hashlib
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MANIFEST = {
    "main": ("grouped", 21, "f78968c1b133f62195ea392712905dd4ff1210e416164de23ea6124536d33624", "reproduce.py"),
}

def extract(name, parent):
    base, count, expected, script = MANIFEST[name]
    target = parent / name
    target.mkdir()
    dest = target / (base + ".zip")
    digest = hashlib.sha256()
    with dest.open("xb") as f:
        for part in range(1, count + 1):
            path = ROOT / "data" / (base + ".zip.%03d" % part)
            data = path.read_bytes()
            digest.update(data)
            f.write(data)
    if digest.hexdigest() != expected:
        raise ValueError("Archive verification failed: " + base)
    print("SHA-256 verified:", dest.name, flush=True)
    with ZipFile(dest) as z:
        for rel in z.namelist():
            if not (target / rel).resolve().is_relative_to(target.resolve()):
                raise ValueError("Unsafe archive path")
        z.extractall(target)
    return target / script

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["all", *MANIFEST], default="all")
    p.add_argument("--keep", type=Path, help="New output directory for archives, code and results")
    p.add_argument("--extract-only", action="store_true", help="Requires --keep")
    args = p.parse_args()
    if args.extract_only and args.keep is None:
        p.error("Please specify a new output directory with --keep")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    with TemporaryDirectory(prefix="fp_") as tmp:
        out = Path(tmp) if args.keep is None else args.keep.resolve()
        if args.keep is not None:
            out.mkdir(parents=True, exist_ok=False)
        for case in MANIFEST if args.case == "all" else [args.case]:
            script = extract(case, out)
            if not args.extract_only:
                subprocess.run([sys.executable, script.name], cwd=script.parent, check=True)

if __name__ == "__main__":
    main()
