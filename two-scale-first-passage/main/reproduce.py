from pathlib import Path
import sys, os, subprocess

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
for folder, script, extra in [
    ("models", "reproduce_tables", []),
    ("diagnostics", "decision", ["../models"]),
    ("diagnostics", "crosscheck", ["../models"]),
    ("diagnostics", "summarize", ["../models"]),
    ("mfmc", "rebuild", []),
    ("frame_validation", "verify", []),
]:
    print(folder, script, flush=True)
    subprocess.run(
        [sys.executable, script + ".py", *extra],
        cwd=Path(__file__).resolve().parent / folder,
        check=True,
    )
print("All grouped comparisons completed.")
