"""Summaries for the probability, response-error and independent-reference comparisons."""

import csv
import numpy as np


def read_reference(directory, out):
    with (directory / "reference_moments.csv").open() as f:
        rows = list(csv.DictReader(f))
    thresholds = sorted({float(r["threshold"]) for r in rows})
    quantile = 1.959963984540054
    report = []
    for b in thresholds:
        group = [r for r in rows if float(r["threshold"]) == b]
        n = sum(int(r["count"]) for r in group)
        s = sum(float(r["sum_weighted_events"]) for r in group)
        ss = sum(float(r["sum_squared_weighted_events"]) for r in group)
        mean = s / n
        se = np.sqrt((ss - s * s / n) / (n - 1) / n)
        report.append(
            [b, n, mean, se, mean - quantile * se, mean + quantile * se, 100 * quantile * se / mean]
        )
    with (out / "reference_intervals.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            (
                "threshold",
                "samples",
                "probability",
                "standard_error",
                "lower_95",
                "upper_95",
                "relative_half_width_percent",
            )
        )
        wr.writerows(report)
    return np.array(report)[:, 2]


def extra_statistics(directory, out, ratios, reference, uncorrected=None):
    stats = {
        method: {
            "percentile_90_absolute_relative_error_percent": np.quantile(
                100 * np.abs(values - 1), 0.9, axis=0
            ).tolist(),
            "max_absolute_relative_error_percent": float(
                np.max(100 * np.abs(values - 1))
            ),
        }
        for method, values in ratios.items()
    }
    if uncorrected is None:
        with (directory / "uncorrected.csv").open() as f:
            rows = list(csv.DictReader(f))
        uncorrected = {
            k: np.array([float(r[k]) for r in rows]).reshape(40, 3)
            for k in ("lf", "lf_nn")
        }
    stats["uncorrected_rrmse_percent"] = {
        k: (100 * np.sqrt(np.mean((values / reference - 1) ** 2, axis=0))).tolist()
        for k, values in uncorrected.items()
    }
    import json

    (out / "error_statistics.json").write_text(json.dumps(stats, indent=2))
