"""Compute a paired first-passage estimate. Reference arrays are read only after simulation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
SIZES = (2048, 4096, 8192)
BUDGETS = (32, 64)
MODELS = {"analytical": 12288, "duffing": 4096, "frame": 512}


def analytical(n, h, g):
    from peak_interpolation import calibration, rr, draw_residuals, callback

    model, _, _, alloc, _, _ = calibration()
    seed = 364195320 + g
    x, w = model.transform((rr(seed, 313, n).random(n) + np.arange(n))[None] / n)
    calls = []

    def solve(p):
        calls.append(len(p))
        if sum(calls) > h:
            raise RuntimeError("HF budget exceeded")
        return callback(p)

    terms = {}
    for k in range(3):
        y, _, a = draw_residuals(
            x, w, model, k, h, [seed], alloc[int(h == 64), k] - 1, [0, 2], solve, True
        )
        np.testing.assert_allclose(
            y, a["tail"] + a["shift"] + a["final"], atol=2e-18, rtol=1e-12
        )
        for key in (
            "indices",
            "phase",
            "Q",
            "last",
            "prob",
            "x",
            "w",
            "v",
            "yy",
            "hf_event",
            "amplitude_ratio",
            "tail",
            "shift",
            "final",
        ):
            terms[f"limit{k}_{key}"] = a[key][0]
        terms[f"limit{k}_output"] = y[0]
    assert sum(calls) == h
    terms["probability"] = np.stack([terms[f"limit{k}_output"] for k in range(3)], axis=1)
    return terms, dict(seed=seed, shared_hf=h, hf_by_limit=alloc[int(h == 64)].tolist())


def duffing(n, h, g):
    from evaluate import estimate

    arrays = {}
    info = {}
    for label, arm in (("preset", "S"), ("adaptive", "T")):
        rec, part = estimate(n, h, arm, g)
        arrays.update({label + "_" + key: value for key, value in part.items()})
        info[label] = {
            k: rec[k]
            for k in (
                "seed",
                "orientation_count",
                "lf256_screen",
                "lf640",
                "lf1280",
                "hf5120",
                "pilot",
            )
        }
    arrays["probability"] = np.stack(
        [arrays[a + "_probability"] for a in ("preset", "adaptive")]
    )
    return arrays, info


def frame(n, h, g, shared, source):
    from evaluate import estimate

    records, info = estimate(n, h, g, source, "both", prepared=shared)
    arrays = {k: info.pop(k) for k in ("hf_inputs", "likelihoods", "peaks")}
    for j, (label, value, details) in enumerate(records):
        arrays[label + "_terms"] = np.stack(
            [details[t] for t in ("first", "update", "residual")]
        )
        np.testing.assert_allclose(arrays[label + "_terms"].sum(axis=0), value, atol=1e-15)
        for k in ("I", "hf", "pilot", "pi", "rho", "Y", "c"):
            if j == 0:
                arrays[k] = details[k]
            else:
                np.testing.assert_array_equal(arrays[k], details[k])
    correction = (
        (arrays["likelihoods"] / arrays["rho"][:, None]).T
        @ ((arrays["Y"] - arrays["c"]) / arrays["pi"])
        / 16384
    )
    np.testing.assert_allclose(correction, records[0][2]["residual"], atol=1e-15)
    arrays["probability"] = np.stack([row[1] for row in records])
    return arrays, info


def verify(model, n, h, g, d, info, repeat):
    j, k = SIZES.index(n), BUDGETS.index(h)
    ix = 2 * j + k
    rfile = "frame_repeat" if repeat else model
    with np.load(ROOT / "records" / (rfile + ".npz"), allow_pickle=False) as dat:
        if model == "analytical":
            target = dat["est"][g, ix]
            if g == 0 and not repeat:
                for t in range(3):
                    ids = d[f"limit{t}_indices"]
                    saved = dat["indices"][0, ix, t]
                    np.testing.assert_array_equal(ids, saved[: len(ids)])
                    assert d[f"limit{t}_last"] == saved[-1]
        elif model == "duffing":
            target = dat["est"][g, j, :, k]
            if g == 0 and not repeat:
                with np.load(ROOT / "expected/duffing.npz") as a:
                    for i, arm in enumerate(("preset", "adaptive")):
                        ids = d[arm + "_hf_indices"]
                        np.testing.assert_array_equal(ids, a["ids"][j, i, k, :h])
                        np.testing.assert_array_equal(
                            d[arm + "_pilot_indices"], a["pilot"][j, i, k]
                        )
                        np.testing.assert_allclose(
                            d[arm + "_hf_probability"][ids],
                            a["pi"][j, i, k, :h],
                            rtol=2e-10,
                            atol=1e-13,
                        )
        else:
            target = dat["first"][g, ix]
            info["input_hash_match"] = bool(str(dat["sha256"][g]) == info["seed_hash"])
            if not info["input_hash_match"]:
                raise ValueError(
                    "Frame input digest differs. Check library versions, processor and Numba cache."
                )
            if g == 0 and not repeat:
                with np.load(ROOT / "expected/frame.npz") as a:
                    q = a["query"][ix, :h]
                    np.testing.assert_array_equal(d["I"], a["candidates"][ix, :n])
                    np.testing.assert_array_equal(d["hf"], q[:, 0])
                    np.testing.assert_allclose(
                        np.c_[d["rho"], d["pi"], d["c"]], q[:, 1:4], rtol=2e-10, atol=1e-13
                    )
                    np.testing.assert_array_equal(d["Y"], q[:, 4])
                    assert info["pilot"] == q[:, 5].sum()
        np.testing.assert_allclose(d["probability"], target, rtol=2.0e-10, atol=2.0e-15)
        info["maximum_absolute_difference"] = float(np.max(abs(d["probability"] - target)))
        info["selection_trace_checked"] = g == 0 and not repeat


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable scientific checks.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=list(MODELS))
    p.add_argument("--n", type=int, choices=SIZES, default=2048)
    p.add_argument("--hf", type=int, choices=BUDGETS, default=32)
    p.add_argument(
        "--grid", action="store_true", help="Run all six settings for this input group."
    )
    p.add_argument("--repeat", action="store_true", help="Use the 768-group frame repeat.")
    p.add_argument("--group", type=int, default=0)
    p.add_argument("--output", type=Path, default=ROOT / "results")
    p.add_argument(
        "--no-check",
        action="store_true",
        help="Skip reading the statistical records after solving.",
    )
    args = p.parse_args()
    case = args.case
    if args.repeat and case != "frame":
        p.error("--repeat applies only to the frame")
    source = "replication" if args.repeat else "primary"
    maximum = 768 if args.repeat else MODELS[case]
    if not 0 <= args.group < maximum:
        p.error(f"Group must be in 0..{maximum - 1}.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    base = ROOT / "src" / case
    os.chdir(base)
    sys.path.insert(0, str(base))
    libraries = {
        "analytical": "examples/Analytical/Analytical",
        "duffing": "examples/Duffing/Duffing",
        "frame": "assets/code",
    }
    sys.path.insert(1, str(base / libraries[case]))
    if case == "duffing":
        os.chdir(base / libraries[case])
    shared = None
    if case == "frame":
        subprocess.run(
            [sys.executable, str(base / "prepare_kernels.py")], cwd=base, check=True
        )
        from evaluate import inputs

        shared = inputs(source, args.group, False)
    steps = [(n, h) for n in SIZES for h in BUDGETS] if args.grid else [(args.n, args.hf)]
    for n, h in steps:
        if case == "frame":
            arrays, info = frame(n, h, args.group, shared, source)
        elif case == "analytical":
            arrays, info = analytical(n, h, args.group)
        else:
            arrays, info = duffing(n, h, args.group)
        if not args.no_check:
            verify(case, n, h, args.group, arrays, info, args.repeat)
        info.update(
            case=case,
            group=args.group,
            candidates=n,
            hf_budget=h,
            single=arrays["probability"][0].tolist(),
            two=arrays["probability"][1].tolist(),
        )
        tag = "frame_repeat" if args.repeat else case
        prefix = out / f"{tag}_{args.group}_{n}_{h}"
        np.savez_compressed(prefix.with_suffix(".npz"), **arrays)
        prefix.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(
            prefix.name,
            info.get("maximum_absolute_difference", "unchecked"),
            info["single"],
            info["two"],
            flush=True,
        )


if __name__ == "__main__":
    main()
