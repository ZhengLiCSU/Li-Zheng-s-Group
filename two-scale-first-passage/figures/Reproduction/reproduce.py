"""Rebuild the requested figures from their original numerical arrays in a fresh directory."""

from pathlib import Path
import sys, os, subprocess, json, argparse, hashlib

ROOT = Path(__file__).resolve().parent


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("output", type=Path)
    args.add_argument(
        "figures",
        nargs="*",
        help="Figure identifiers, separated by spaces. Omit to render every figure.",
    )
    args.add_argument("--engine", choices=["both", "python", "origin"], default="both")
    opt = args.parse_args()
    ids = json.loads((ROOT / "visual_spec.json").read_text(encoding="utf-8-sig"))["sources"]
    numbers = list(opt.figures or ids.keys())
    assert len(set(numbers)) == len(numbers) and all(k in ids for k in numbers)
    for k, v in json.loads((ROOT / "provenance.json").read_text(encoding="utf8"))[
        "hashes"
    ].items():
        if hashlib.sha256((ROOT / "data" / k).read_bytes()).hexdigest() != v:
            raise ValueError("Numerical source changed: " + k)
    dest = opt.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")

    def run(name):
        subprocess.run(
            [sys.executable, "-B", "-u", str(ROOT / name), str(dest), *numbers],
            env=env,
            check=True,
            cwd=ROOT,
        )

    if "9" in numbers and opt.engine == "python":
        if len(numbers) == 1:
            args.error("Figure 9 requires OriginPro.")
        print("Skipping Figure 9, which requires OriginPro.")
        numbers.remove("9")
    if "9" in numbers:
        numbers.remove("9")
        fp = dest / "Fig09"
        if fp.exists():
            raise FileExistsError(fp)
        fp.mkdir()
        for name in ["origin9.py", "mesh9.py"]:
            subprocess.run(
                [sys.executable, "-B", "-u", str(ROOT / name), str(fp)],
                env=env,
                check=True,
                cwd=ROOT,
            )
    if not numbers:
        return
    if opt.engine in ("both", "python"):
        run("plot_python.py")
    if opt.engine in ("both", "origin"):
        run("native_batch.py")
        import pymupdf as fitz
        from embed import fix, blue

        for k in numbers:
            name = "Fig%02d" % int(k)
            with fitz.open(dest / name / "figure_origin.pdf") as d:
                fix(d)
                if int(k) == 10:
                    blue(d)
                d.save(dest / name / (name + ".pdf"), garbage=4, deflate=True)


if __name__ == "__main__":
    main()
