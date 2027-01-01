"""Run the paired comparisons from the archived observations."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def extract(dest, models, figures):
    dest.mkdir(parents=True, exist_ok=False)
    for name in ["main", "additional", "crossed"] + (["figures"] if figures else []):
        shutil.copytree(
            ROOT / name,
            dest / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".ruff_cache"),
        )
    directory = ROOT / "data"
    archives = json.loads((directory / "archives.json").read_text())
    for key, meta in archives.items():
        if (key == "parameters" and not models) or (key == "plots" and not figures):
            continue
        contents = b"".join(p.read_bytes() for p in sorted(directory.glob(key + ".zip.*")))
        if sha256(contents).hexdigest() != meta["sha256"]:
            raise ValueError(f"Check the data files for {key}.")
        with ZipFile(BytesIO(contents)) as archive:
            if len(archive.namelist()) != meta["files"]:
                raise ValueError(key)
            for member in archive.namelist():
                target = (dest / member).resolve()
                if (
                    not target.is_relative_to(dest)
                    or target.exists()
                    or target.suffix not in {".npz", ".pt", ".npy", ".mat", ".csv"}
                ):
                    raise ValueError(member)
            archive.extractall(dest)
        print(f"{key}: {meta['files']} files", flush=True)


def run(dest):
    for folder, script in [
        ("main", "reproduce"),
        ("crossed", "reproduce"),
        ("additional", "response_error"),
        ("additional", "paired_probability"),
        ("additional", "duffing_integral"),
        ("additional", "frame_sensitivity"),
    ]:
        print(f"{folder}/{script}.py", flush=True)
        subprocess.run([sys.executable, script + ".py"], cwd=dest / folder, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keep", type=Path, help="New directory for scripts, inputs and results"
    )
    parser.add_argument(
        "--models", action="store_true", help="Include fitted solver parameters"
    )
    parser.add_argument(
        "--figures", action="store_true", help="Include plotting scripts and arrays"
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Set up the workspace without computing statistics",
    )
    args = parser.parse_args()
    if args.extract_only and args.keep is None:
        parser.error("--extract-only requires --keep")
    with TemporaryDirectory() as tmp:
        dest = (args.keep or Path(tmp) / "study").resolve()
        if dest.exists():
            parser.error("Choose a new directory for --keep.")
        if any(
            dest.is_relative_to(ROOT / p)
            for p in ("main", "crossed", "additional", "figures", "data")
        ):
            parser.error("Choose a directory outside the source and data folders.")
        extract(dest, args.models, args.figures)
        if not args.extract_only:
            run(dest)


if __name__ == "__main__":
    main()
