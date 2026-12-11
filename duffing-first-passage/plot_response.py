"""Draw the Duffing response diagnostics using only the reconstructed current pool."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

BLACK, BLUE, RED = "#222222", "#183c73", "#b62633"
LIGHT_BLUE, LIGHT_RED = "#496da5", "#c4545d"
DIVERGING = LinearSegmentedColormap.from_list(
    "navy_white_red", ["#0d1857", "#285bb3", "#ffffff", "#c4373c", "#68000a"]
)
DIVERGING.set_bad("white")
EUCLID = (
    "Euclid" if any(f.name == "Euclid" for f in fontManager.ttflist) else "STIXGeneral"
)
plt.rcParams.update(
    {
        "font.family": [EUCLID, "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.3,
        "axes.titleweight": "normal",
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#343434",
        "axes.labelpad": 2.7,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 7.1,
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "legend.borderaxespad": 0.65,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
STYLE = (
    (BLACK, "-", "s", "HF"),
    (BLUE, "--", "v", "LF"),
    (RED, "-.", "o", "LF + NN"),
)


def setup_axis(axis, letter, title, *, grid=True):
    axis.set_title(f"({letter}) {title}", loc="left", pad=5)
    axis.tick_params(top=True, right=True, pad=2.6)
    axis.set_axisbelow(True)
    if grid:
        axis.grid(axis="y", color="#e9e9e9", lw=0.55)


def draw_path(axis, x_values, y_values, *, marks=None):
    for (color, line, marker, label), x, y in zip(
        STYLE, x_values, y_values, strict=True
    ):
        axis.plot(
            x,
            y,
            color=color,
            ls=line,
            lw=1.05,
            marker=marker if marks else None,
            mfc="white",
            mec=color,
            mew=0.9,
            ms=2.65,
            markevery=marks,
            label=label,
        )


def plot_traces(axis, time, histories, trial, channel):
    draw_path(
        axis, [time] * 3, [values[trial, channel] for values in histories], marks=77
    )
    axis.set_xlim(0, time[-1])
    axis.set_xticks([0, 2.5, 5, 7.5, 10])
    axis.set_xticklabels(["0", "2.5", "5", "7.5", "10"])
    axis.set_xlabel("Time (s)")


def plot_peak(axis, high_peak, predicted_peak, gate, threshold, chosen_color):
    gated = np.flatnonzero(gate)
    axis.scatter(
        high_peak, predicted_peak, s=3.4, c="#747d86", alpha=0.24, linewidths=0
    )
    axis.scatter(
        high_peak[gated],
        predicted_peak[gated],
        s=5.2,
        c=chosen_color,
        alpha=0.62,
        linewidths=0,
    )
    extent = (0, float(np.ceil(np.max([high_peak, predicted_peak]))))
    axis.plot(extent, extent, ls="--", color=BLACK, lw=0.7)
    axis.set(xlim=extent, ylim=extent, xlabel="HF peak", ylabel="Predicted peak")
    axis.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    axis.text(
        0.055,
        0.94,
        f"Limit = {threshold:.3f}",
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=7.0,
    )
    inset = axis.inset_axes([0.57, 0.17, 0.395, 0.365])
    offset = 0.28
    zoom = (threshold - offset, threshold + offset)
    local = (high_peak >= zoom[0]) & (high_peak <= zoom[1])
    inset.scatter(
        high_peak[local],
        predicted_peak[local],
        s=4.4,
        c="#747d86",
        alpha=0.39,
        linewidths=0,
    )
    show_gate = local & gate
    inset.scatter(
        high_peak[show_gate],
        predicted_peak[show_gate],
        s=5,
        c=chosen_color,
        alpha=0.69,
        linewidths=0,
    )
    inset.plot(zoom, zoom, ls="--", color="0.28", lw=0.72)
    inset.axhline(threshold, c="#666666", lw=0.65, ls=":")
    inset.axvline(threshold, c="#666666", lw=0.65, ls=":")
    inset.set(xlim=zoom, ylim=zoom, xticks=[4.05, 4.5], yticks=[])
    inset.tick_params(axis="x", length=1.6, pad=2.7, labelsize=5.7)
    axis.indicate_inset_zoom(inset, edgecolor="0.28", lw=0.57, alpha=0.75)


def plot_error_cdf(axis, histories):
    high, lf, hybrid = histories
    norm = np.sum(high**2, axis=(1, 2))
    for prediction, (color, line, marker, label) in zip(
        (lf, hybrid), STYLE[1:], strict=True
    ):
        error = 100 * np.sqrt(np.sum((prediction - high) ** 2, axis=(1, 2)) / norm)
        sorted_error = np.sort(error)
        frequency = np.arange(1, len(error) + 1) / len(error)
        axis.step(
            sorted_error,
            frequency,
            where="post",
            color=color,
            ls=line,
            lw=1.2,
            marker=marker,
            mfc="white",
            mew=0.8,
            ms=2.8,
            markevery=294,
            label=label,
        )
    axis.set(
        ylim=(0, 1.03),
        xscale="log",
        xlabel="Time-history relative RMSE (%)",
        ylabel="Empirical cumulative fraction",
    )
    axis.legend(loc="upper left")


def figure_08(data):
    width, height = 4182, 3708
    fig, grid = plt.subplots(3, 3, figsize=(width / 600, height / 600))
    fig.subplots_adjust(
        left=0.092, right=0.978, top=0.951, bottom=0.082, wspace=0.38, hspace=0.58
    )
    histories = (data["hf_paths"], data["lf_paths"], data["hybrid_paths"])
    time, traces = data["t"], data["trace_rows"]
    names = ("Displacement", "Velocity")
    units = ("Displacement / (0.055 m)", "Velocity / (0.38 m/s)")
    for channel in range(2):
        span = np.ceil(np.max([abs(path[traces, channel]).max() for path in histories]))
        for column, trial in enumerate(traces):
            axis = grid[channel, column]
            setup_axis(
                axis,
                "abcdef"[channel * 3 + column],
                f"{names[channel]}, case {column + 1}",
            )
            plot_traces(axis, time, histories, trial, channel)
            axis.set_ylim(-span, span + (0.35 if channel == 0 else 0))
            axis.yaxis.set_major_locator(MaxNLocator(5, symmetric=True, integer=True))
            if column == 0:
                axis.set_ylabel(units[channel])
    grid[0, 0].legend(
        loc="upper left",
        ncols=3,
        columnspacing=0.60,
        handlelength=1.7,
        handletextpad=0.30,
    )
    threshold = data["thresholds"][1]
    high_peak = data["hf_terminal"]
    bands = (
        (grid[2, 0], data["lf_terminal"], BLUE, "g", "LF substep peak"),
        (grid[2, 1], data["hybrid_terminal"], RED, "h", "Gated LF + NN peak"),
    )
    for axis, peak, color, letter, title in bands:
        setup_axis(axis, letter, title)
        plot_peak(axis, high_peak, peak, data["gate"], threshold, color)
    setup_axis(grid[2, 2], "i", "Time-history error", grid=False)
    plot_error_cdf(grid[2, 2], histories)
    return fig, grid, (width, height)


def colorbar(fig, axis, artist, label, **kwargs):
    loc = axis.get_position()
    scale = fig.add_axes([loc.x1 + 0.012, loc.y0, 0.012, loc.height])
    bar = fig.colorbar(artist, cax=scale, **kwargs)
    bar.ax.tick_params(labelsize=7.2, length=2.5, pad=1.8)
    bar.set_label(label, fontsize=7.6, labelpad=3.0)
    return bar


def figure_09(data):
    width, height = 3948, 3252
    fig, grid = plt.subplots(2, 2, figsize=(width / 600, height / 600))
    fig.subplots_adjust(
        left=0.108, right=0.866, top=0.928, bottom=0.106, wspace=0.42, hspace=0.40
    )
    high, lf, hybrid = (data[k] for k in ("hf_paths", "lf_paths", "hybrid_paths"))
    time = data["t"]
    threshold = float(data["thresholds"][0])
    phase = int(data["phase_row"])
    axis = grid[0, 0]
    setup_axis(axis, "a", "Phase paths near the limit", grid=False)
    axis.axhline(threshold, color="#757575", linestyle=":", linewidth=0.8)
    axis.axhline(-threshold, color="#757575", linestyle=":", linewidth=0.8)
    selected = [paths[phase] for paths in (high, lf, hybrid)]
    draw_path(
        axis, [path[0] for path in selected], [path[1] for path in selected], marks=151
    )
    vmax = float(np.ceil(np.max([abs(path[1]).max() for path in selected]) * 1.32))
    umax = float(np.ceil(np.max([abs(path[0]).max() for path in selected]) * 1.04))
    axis.set(
        xlim=(-umax, umax),
        ylim=(-vmax, vmax),
        xlabel="Displacement / (0.055 m)",
        ylabel="Velocity / (0.38 m/s)",
    )
    axis.legend(
        loc="upper left",
        bbox_to_anchor=(0.003, 1.004),
        ncols=3,
        columnspacing=0.67,
        handletextpad=0.4,
    )
    axis.text(
        0.965,
        threshold,
        "Limit",
        ha="right",
        va="bottom",
        fontsize=6.5,
        transform=axis.get_yaxis_transform(),
    )
    axis.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(5, integer=True))

    axis = grid[0, 1]
    setup_axis(axis, "b", "HF phase-space occupancy", grid=False)
    umax, vmax = np.ceil(np.max(abs(high), axis=(0, 2)))
    hist, xedges, yedges = np.histogram2d(
        high[:, 0].ravel(),
        high[:, 1].ravel(),
        bins=[142, 145],
        range=[[-umax, umax], [-vmax, vmax]],
    )
    img = axis.pcolormesh(
        xedges,
        yedges,
        np.ma.masked_equal(hist.T, 0),
        cmap=DIVERGING,
        norm=LogNorm(vmin=1, vmax=hist.max()),
        shading="flat",
        rasterized=True,
    )
    axis.add_patch(
        Rectangle(
            (-threshold, -threshold),
            2 * threshold,
            2 * threshold,
            facecolor="none",
            edgecolor="#343434",
            lw=0.78,
            ls=(0, (4, 3)),
        )
    )
    axis.text(
        0.045,
        0.95,
        f"Limit = {threshold:.3f}",
        transform=axis.transAxes,
        fontsize=6.9,
        va="top",
    )
    axis.set(
        xlim=(-umax, umax),
        ylim=(-vmax, vmax),
        xlabel="Displacement / (0.055 m)",
        ylabel="Velocity / (0.38 m/s)",
    )
    axis.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    colorbar(fig, axis, img, "Time-point count", ticks=[1, 10, 100, 1000, 10000])

    axis = grid[1, 0]
    setup_axis(axis, "c", "HF response across inputs", grid=False)
    response = np.max(np.abs(high), axis=1)
    median, p90, p99 = np.quantile(response, [0.50, 0.90, 0.99], axis=0)
    axis.fill_between(time, median, p90, color="#c8c9cb", alpha=0.32, linewidth=0)
    axis.fill_between(time, p90, p99, color="#e6e6e6", alpha=0.42, linewidth=0)
    for curve, (color, line, marker, label) in zip(
        (median, p90, p99),
        [
            (BLACK, "-", "s", "Median"),
            (BLUE, "--", "v", "90th percentile"),
            (RED, "-.", "o", "99th percentile"),
        ],
        strict=True,
    ):
        axis.plot(
            time,
            curve,
            color=color,
            ls=line,
            marker=marker,
            mfc="white",
            label=label,
            markevery=77,
            lw=1.06,
            ms=2.7,
            mew=0.8,
        )
    axis.axhline(threshold, color="#757575", ls=":", lw=0.7)
    axis.set(
        xlim=(0, time[-1]),
        ylim=(0, float(np.ceil(p99.max() * 1.46))),
        xlabel="Time (s)",
        ylabel="Instantaneous normalized response",
    )
    axis.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    axis.legend(loc="upper left")

    axis = grid[1, 1]
    setup_axis(axis, "d", "Change in time-history error", grid=False)
    gate_rows = np.flatnonzero(data["gate"])
    order = gate_rows[np.argsort(data["hf_terminal"][gate_rows], kind="stable")]
    error_change = np.max(np.abs(hybrid[order] - high[order]), axis=1) - np.max(
        np.abs(lf[order] - high[order]), axis=1
    )
    edge = float(np.ceil(np.quantile(np.abs(error_change), 0.98) * 2) / 2)
    img = axis.imshow(
        error_change,
        extent=(0, time[-1], 0.5, len(order) + 0.5),
        aspect="auto",
        origin="lower",
        cmap=DIVERGING,
        norm=TwoSlopeNorm(0, vmin=-edge, vmax=edge),
        interpolation="nearest",
        rasterized=True,
    )
    axis.set(
        xlabel="Time (s)",
        ylabel="Case ordered by HF peak",
        yticks=[1, 60, 120, 180, len(order)],
    )
    colorbar(fig, axis, img, "Change in absolute error", extend="both")
    return fig, grid, (width, height), edge
