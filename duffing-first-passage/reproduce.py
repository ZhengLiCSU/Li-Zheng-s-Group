"""Command-line interface for the Duffing oscillator benchmark."""

import argparse
import csv
from pathlib import Path
from experiment import (
    evaluate,
    proposal,
    trained_model,
    run_reference,
    LIMITS,
    REFERENCE,
    SAMPLE_SIZE,
    CP,
    PARAM,
)
import numpy as np

METHODS = ("hybrid64", "lf64", "direct64", "full_hf")
HEADER = ("repeat", "method", "hf", "threshold", "reference", "estimate", "checkpoint")
BUNDLED = PARAM.parent / "benchmark"


def read_estimates(path):
    with path.open(newline="", encoding="utf-8") as f:
        return {
            (
                int(r["repeat"]),
                r["method"],
                int(r["checkpoint"]),
                float(r["threshold"]),
            ): float(r["estimate"])
            for r in csv.DictReader(f)
        }


def table(records, out):
    curves, ratios = {}, {}
    summary = []
    for method in METHODS:
        checkpoints = (SAMPLE_SIZE,) if method == "full_hf" else CP
        means = []
        for n in checkpoints:
            sample = np.array(
                [[records[i, method, n, b] for b in LIMITS] for i in range(1, 41)]
            )
            rmse = np.sqrt(np.mean((sample - REFERENCE) ** 2, axis=0))
            means.append(100 * rmse / REFERENCE)
        curves[method] = np.array(means)
        ratios[method] = sample / REFERENCE
        for b, r, m, e, rr in zip(LIMITS, REFERENCE, sample.mean(0), rmse, means[-1]):
            summary.append((method, b, r, m, e, rr))
        print(f"{method:10s} RRMSE (%): " + "  ".join(f"{v:.2f}" for v in means[-1]))
    with (out / "probability_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "method",
                "threshold",
                "reference",
                "mean_probability",
                "rmse",
                "rrmse_percent",
            )
        )
        w.writerows(summary)
    return np.arange(1, 41), LIMITS, np.array(CP), ratios, curves


def simulate(index, out, framework_only):
    result = evaluate(index, proposal(), trained_model(), framework_only)
    fn = out / f"repeat_{index + 1:02}.csv"
    with fn.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for (method, n), v in result.items():
            for b, r, x in zip(LIMITS, REFERENCE, v):
                w.writerow(
                    (
                        index + 1,
                        method,
                        SAMPLE_SIZE if method == "full_hf" else (0 if n == 0 else 64),
                        b,
                        r,
                        x,
                        n,
                    )
                )
    return fn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["summary", "simulate", "reference", "calibrate", "figures"]
    )
    parser.add_argument(
        "--repeat",
        nargs="+",
        type=int,
        choices=range(1, 41),
        metavar="1..40",
        help="default: all 40",
    )
    parser.add_argument(
        "--framework-only",
        action="store_true",
        help="perform only the 64 sequential HF analyses",
    )
    parser.add_argument(
        "--from-simulation",
        action="store_true",
        help="read repeat_01.csv through repeat_40.csv from the output directory",
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "calibrate":
        from experiment import calibrate_thresholds

        values = calibrate_thresholds()
        np.savetxt(
            out / "calibrated_thresholds.csv", values, header="threshold", comments=""
        )
        print(values)
        return
    if args.command == "reference":
        values = run_reference()
        np.savetxt(
            out / "reference_probabilities.csv",
            np.column_stack((LIMITS, values)),
            delimiter=",",
            header="threshold,probability",
            comments="",
        )
        print(values)
        return
    archive = read_estimates(BUNDLED / "estimates.csv")
    with (BUNDLED / "uncorrected.csv").open() as f:
        for row in csv.DictReader(f):
            for arm in ("lf", "lf_nn"):
                archive[
                    int(row["repeat"]), "uncorrected_" + arm, 0, float(row["threshold"])
                ] = float(row[arm])
    if args.command == "simulate":
        from concurrent.futures import ProcessPoolExecutor, as_completed

        def check(i, fn):
            current = read_estimates(fn)
            mx = max(
                abs(value / archive[k] - 1)
                for k, value in current.items()
                if archive[k]
            )
            print(
                f"Repetition {i}: maximum relative difference from supplied results = {mx:.3g}",
                flush=True,
            )

        indices = sorted(set(args.repeat or range(1, 41)))
        if args.jobs < 1:
            raise ValueError("jobs must be positive")
        if args.jobs == 1:
            for i in indices:
                check(i, simulate(i - 1, out, args.framework_only))
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as ex:
                pending = {
                    ex.submit(simulate, i - 1, out, args.framework_only): i
                    for i in indices
                }
                for f in as_completed(pending):
                    check(pending[f], f.result())
        return
    if args.from_simulation:
        archive = {}
        for i in range(1, 41):
            archive.update(read_estimates(out / f"repeat_{i:02}.csv"))
    data = table(archive, out)
    from statistics_duffing import read_reference, extra_statistics

    np.testing.assert_allclose(read_reference(BUNDLED, out), REFERENCE, rtol=1e-12)
    uc = (
        {
            k: np.array(
                [
                    [archive[i, "uncorrected_" + k, 0, b] for b in LIMITS]
                    for i in range(1, 41)
                ]
            )
            for k in ("lf", "lf_nn")
        }
        if (1, "uncorrected_lf", 0, LIMITS[0]) in archive
        else None
    )
    extra_statistics(BUNDLED, out, data[3], REFERENCE, uc)
    if args.command == "figures":
        import plot_probability as plot
        from response_figures import response_figures

        plot.figure11(data, out)
        plot.figure12(data, out)
        response_figures(out)


if __name__ == "__main__":
    main()
