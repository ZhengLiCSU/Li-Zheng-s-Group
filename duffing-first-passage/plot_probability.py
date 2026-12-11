import csv
import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

DPI = 600
PIXELS = {10: (4297, 1253), 11: (4297, 2648), 12: (3134, 1209)}
METHODS = ("hybrid64", "lf64", "direct64")
NREPEAT = 40
RED, BLUE, DARK, GRAY = "#bd2337", "#214887", "#262728", "#777d83"
METHOD_STYLE = {
    "hybrid64": ("Proposed framework", RED, "o", "-"),
    "lf64": ("LF+HF correction", BLUE, "s", (0, (4, 2))),
    "direct64": ("Direct HF IS", DARK, "^", (0, (1, 1.5))),
}
LEVELS = (r"$10^{-3}$", r"$10^{-4}$", r"$10^{-5}$")
LEVEL_STYLE = (
    (DARK, "s", "-"),
    (RED, "o", (0, (4, 2))),
    (BLUE, "v", (0, (3, 1, 1, 1))),
)

mpl.rcParams.update(
    {
        "font.family": ["STIXGeneral", "DejaVu Sans", "sans-serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.1,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.4,
        "axes.linewidth": 0.70,
        "axes.edgecolor": DARK,
        "axes.labelcolor": DARK,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": 7.7,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.55,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.facecolor": "white",
    }
)


def export(number, fig, out):
    fig.savefig(out / f"Figure_{number:02d}.pdf")
    plt.close(fig)


def write_rows(path, names, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerows(rows)


def create_figure(number, shape, **margins):
    page_size = np.nextafter(np.asarray(PIXELS[number], dtype=float) / DPI, np.inf)
    fig, axs = plt.subplots(*shape, figsize=page_size, squeeze=False)
    fig.subplots_adjust(**margins)
    for ax in axs.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e5e7", linewidth=0.55)
    return (fig, axs)


def name_panel(ax, letter, title):
    ax.text(
        0.0,
        1.035,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontweight="bold",
        fontsize=8.5,
    )
    ax.text(
        0.067,
        1.035,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
    )


def key_method(method, points=False):
    label, color, marker, line = METHOD_STYLE[method]
    return Line2D(
        [],
        [],
        label=label,
        color=color,
        linestyle="None" if points else line,
        marker=marker,
        markeredgewidth=0.75,
        markerfacecolor="white",
        markersize=4.2,
        linewidth=1.25,
    )


def figure11(data, out):
    repeat, bounds, checkpoints, final, curves = data
    fig, axs = create_figure(
        11,
        (2, 3),
        left=0.087,
        right=0.986,
        bottom=0.185,
        top=0.823,
        wspace=0.24,
        hspace=0.62,
    )
    fig.legend(
        handles=[key_method(key, points=True) for key in METHODS],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.985),
        ncol=3,
        columnspacing=2.0,
    )
    stacked = np.stack(list(final.values()))
    lo = min(float(stacked.min()), 1.0)
    hi = max(float(stacked.max()), 1.0)
    padding = max(0.065 * (hi - lo), 0.025)
    for j, ax in enumerate(axs[0]):
        name_panel(ax, "abc"[j], f"Threshold {bounds[j]:.3f}")
        ax.axhline(1.0, color="#858d93", lw=0.85, ls=(0, (3, 2)), zorder=1)
        for method, offset in zip(
            ("direct64", "lf64", "hybrid64"), (0.16, 0.0, -0.16), strict=True
        ):
            _, color, marker, _ = METHOD_STYLE[method]
            ax.scatter(
                repeat + offset,
                final[method][:, j],
                s=9 if method == "direct64" else 8,
                marker=marker,
                facecolors="white",
                edgecolors=color,
                alpha=0.82 if method == "direct64" else 0.95,
                linewidths=0.63,
                zorder=2,
            )
        ax.set(
            xlim=(0.0, 41.1),
            ylim=(lo - padding, hi + padding),
            xlabel="Paired repetition",
        )
        ax.set_xticks([1, 10, 20, 30, 40])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        if j == 0:
            ax.set_ylabel("Estimate / reference")
    ax = axs[1, 0]
    name_panel(ax, "d", "Final error at 64 HF")
    final_err = np.vstack([curves[key][-1] for key in METHODS])
    for method in METHODS:
        _, color, marker, line = METHOD_STYLE[method]
        ax.plot(
            range(3),
            curves[method][-1],
            marker=marker,
            markerfacecolor="white",
            markeredgewidth=0.85,
            markersize=4,
            color=color,
            lw=1.3,
            linestyle=line,
        )
    ax.set_xticks(range(3), LEVELS)
    ax.set(xlabel="Nominal probability order", ylabel="Relative RMSE (%)")
    ax.set_xlim(-0.24, 2.24)
    ax.set_ylim(0, 1.1 * float(final_err.max()))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    max_curve = max((float(curves[m].max()) for m in METHODS[:2]))
    for col, method in enumerate(METHODS[:2], 1):
        ax = axs[1, col]
        name_panel(ax, "ef"[col - 1], METHOD_STYLE[method][0])
        for j, (color, marker, line) in enumerate(LEVEL_STYLE):
            ax.plot(
                checkpoints,
                curves[method][:, j],
                color=color,
                marker=marker,
                markeredgewidth=0.9,
                markerfacecolor="white",
                linestyle=line,
                lw=1.22,
                markersize=3.8,
            )
        ax.set(
            xlim=(3, 67), ylim=(0, 1.09 * max_curve), xlabel="Cumulative HF analyses"
        )
        ax.set_xticks([6, 20, 32, 48, 64])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        if col == 1:
            ax.set_ylabel("Relative RMSE (%)")
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                label=level,
                color=style[0],
                marker=style[1],
                linestyle=style[2],
                markerfacecolor="white",
                linewidth=1.2,
                markersize=3.8,
            )
            for level, style in zip(LEVELS, LEVEL_STYLE, strict=True)
        ],
        loc="lower center",
        bbox_to_anchor=(0.688, 0.007),
        ncol=3,
        columnspacing=1.45,
    )
    write_rows(
        out / "Figure_11_data.csv",
        (
            "panel",
            "method",
            "threshold",
            "repetition",
            "cumulative_hf",
            "estimate_over_reference",
            "relative_rmse_percent",
        ),
        [
            (f"{'abc'[j]}", key, bounds[j], idx, 64, final[key][i, j], "")
            for key in METHODS
            for i, idx in enumerate(repeat)
            for j in range(3)
        ]
        + [
            ("d", key, bounds[j], "", 64, "", curves[key][-1, j])
            for key in METHODS
            for j in range(3)
        ]
        + [
            (letter, key, bounds[j], "", value, "", curves[key][i, j])
            for letter, key in zip("ef", METHODS[:2], strict=True)
            for i, value in enumerate(checkpoints)
            for j in range(3)
        ],
    )
    export(11, fig, out)


def figure12(data, out):
    repeat, bounds, _, final, _ = data
    fig, axs = create_figure(
        12, (1, 3), left=0.113, right=0.984, bottom=0.245, top=0.718, wspace=0.205
    )
    fig.legend(
        handles=[key_method(key) for key in METHODS],
        loc="upper center",
        bbox_to_anchor=(0.548, 0.993),
        ncol=3,
        columnspacing=1.23,
    )
    error = {key: 100.0 * np.abs(value - 1.0) for key, value in final.items()}
    xmax = 1.12 * max(10.0, *[float(matrix.max()) for matrix in error.values()])
    xmax = 10 * np.ceil(xmax / 10)
    ticks = [value for value in (0, 10, 30, 100, 300, 1000, 3000) if value < xmax]
    samples = np.arange(1, NREPEAT + 1) / NREPEAT
    for j, ax in enumerate(axs[0]):
        name_panel(ax, "abc"[j], f"Threshold {bounds[j]:.3f}")
        for method in ("direct64", "lf64", "hybrid64"):
            _, color, _, style = METHOD_STYLE[method]
            observed = np.sort(error[method][:, j])
            ax.step(
                np.r_[0, observed, xmax],
                np.r_[0, samples, 1.0],
                where="post",
                linewidth=1.32,
                color=color,
                linestyle=style,
            )
        ax.set_xscale("symlog", linthresh=10, base=10)
        ax.set(
            xlim=(0, xmax), ylim=(0, 1.03), xticks=ticks, yticks=[0, 0.25, 0.5, 0.75, 1]
        )
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        if j:
            ax.tick_params(axis="y", labelleft=False)
        else:
            ax.set_ylabel("Empirical CDF")
    fig.supxlabel("Absolute relative error (%)", x=0.542, y=0.028, size=8.4)
    write_rows(
        out / "Figure_12_data.csv",
        ("method", "threshold", "repetition", "absolute_relative_error_percent"),
        [
            (key, bounds[j], idx, error[key][i, j])
            for key in METHODS
            for i, idx in enumerate(repeat)
            for j in range(3)
        ],
    )
    export(12, fig, out)


def figure10(trace, out):
    meta, candidates, shortfall, series = trace
    b = meta["threshold"]
    fig, axs = create_figure(
        10, (1, 3), left=0.084, right=0.981, bottom=0.238, top=0.722, wspace=0.3
    )
    line_styles = (
        ("LF reported output", GRAY, "o", "None"),
        ("LF substeps", RED, "", (0, (5, 2))),
        ("HF reporting grid", DARK, "", "-"),
    )
    shared_legend = [
        Line2D(
            [],
            [],
            label=label,
            c=color,
            marker=marker,
            ls=line,
            markerfacecolor="white",
            markersize=4.0,
            markeredgewidth=0.8,
            lw=1.22,
        )
        for label, color, marker, line in line_styles
    ]
    fig.legend(
        handles=shared_legend,
        loc="upper center",
        bbox_to_anchor=(0.531, 0.99),
        ncol=3,
        columnspacing=1.42,
    )
    ax = axs[0, 0]
    name_panel(ax, "a", "LF-only input selection")
    ax.scatter(
        candidates,
        shortfall,
        s=7,
        facecolor="#b6bbc0",
        edgecolor="none",
        zorder=2,
        alpha=0.8,
    )
    ax.scatter(
        [meta["substep_lf_peak"]],
        [meta["substep_lf_peak"] - meta["coarse_lf_peak"]],
        s=31,
        color=RED,
        marker="D",
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    ax.axvline(b, color=GRAY, linewidth=0.72, linestyle=(0, (1, 2.5)), zorder=1)
    ax.set(
        xlabel="LF substep peak",
        ylabel="LF peak shortfall",
        xlim=(b - 0.028, b + 0.028),
        ylim=(-0.02, 1.12 * shortfall.max()),
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax = axs[0, 1]
    name_panel(ax, "b", "Running peak")
    for index in (2, 1, 0):
        t, response = series[index]
        _, color, marker, line = line_styles[index]
        values = np.maximum.accumulate(response / b)
        ax.plot(
            t,
            values,
            color=color,
            ls=line,
            marker=marker,
            lw=1.15,
            markersize=2.5,
            markerfacecolor="white",
            markeredgewidth=0.65,
            markevery=4 if index == 0 else None,
        )
    ax.axhline(1.0, color=GRAY, lw=0.75, ls=(0, (1, 2.5)), zorder=1)
    ax.set(xlabel="Time (s)", ylabel="Running peak / limit", xlim=(0, series[2][0][-1]))
    ax.set_ylim(-0.055, max(1.12, meta["hf_peak"] / b + 0.08))
    ax.set_yticks([0, 0.5, 1])
    ax = axs[0, 2]
    name_panel(ax, "c", "Response near LF peak")
    dense_time, dense_response = series[1]
    center = dense_time[int(np.argmax(dense_response))]
    window = (max(0, center - 0.56), min(series[2][0][-1], center + 0.56))
    window_values = []
    for index in (2, 1, 0):
        t, response = series[index]
        _, color, marker, line = line_styles[index]
        selected = (t > window[0]) & (t < window[1])
        drawn_time = t[selected]
        drawn_response = response[selected] / b
        if not marker:
            assert np.all(np.diff(t) > 0)
            drawn_time = np.r_[window[0], drawn_time, window[1]]
            drawn_response = np.r_[
                np.interp(window[0], t, response) / b,
                drawn_response,
                np.interp(window[1], t, response) / b,
            ]
        ax.plot(
            drawn_time,
            drawn_response,
            color=color,
            ls=line,
            marker=marker,
            lw=1.22,
            markersize=3.5,
            markerfacecolor="white",
            markeredgewidth=0.78,
        )
        window_values.extend(response[(t >= window[0]) & (t <= window[1])] / b)
    ax.axhline(1.0, color=GRAY, lw=0.75, ls=(0, (1, 2.5)), zorder=1)
    ax.set(xlabel="Time (s)", ylabel="Demand / limit", xlim=window)
    ymin, ymax = (min(window_values + [1.0]), max(window_values + [1.0]))
    pad = max(0.055 * (ymax - ymin), 0.025)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    with (out / "Figure_10_trace.json").open("w", encoding="utf-8") as stream:
        json.dump(meta, stream, indent=2)
        stream.write("\n")
    write_rows(
        out / "Figure_10_data.csv",
        (
            "panel",
            "series",
            "time_s",
            "threshold",
            "normalized_demand",
            "substep_peak",
            "output_shortfall",
        ),
        [
            ("a", "LF eligible candidate", "", b, "", x, y)
            for x, y in zip(candidates, shortfall, strict=True)
        ]
        + [
            ("bc", style[0], t, b, val, "", "")
            for style, (times, values) in zip(line_styles, series, strict=True)
            for t, val in zip(times, values, strict=True)
        ],
    )
    export(10, fig, out)
