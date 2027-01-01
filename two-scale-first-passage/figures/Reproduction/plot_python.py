"""Independent rendering from the raw arrays. No Origin bitmap is read or embedded."""

import os, sys, argparse, re
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import NullLocator
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from chart import *
from PIL import Image
import pymupdf

FONT = spec["font"]
fm.findfont(FONT, fallback_to_default=False)
matplotlib.rcParams.update(
    {
        "font.family": FONT,
        "text.usetex": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": FONT + ":italic",
        "mathtext.bf": FONT + ":bold",
        "mathtext.fallback": "stix",
        "mathtext.cal": FONT,
        "mathtext.sf": FONT,
        "mathtext.tt": FONT,
        "lines.solid_capstyle": "butt",
        "lines.dash_capstyle": "butt",
        "lines.scale_dashes": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "lines.antialiased": True,
        "patch.antialiased": True,
        "text.antialiased": True,
        "path.simplify": False,
        "agg.path.chunksize": 0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)
PALETTES = json.loads((ROOT / "color_scales.json").read_text())
SCALE = 1.14
MS = spec["symbol_size_pt"] / SCALE
LW = spec["line_width_pt"] / SCALE
MARK = {
    0: "None",
    1: "s",
    2: "o",
    3: "^",
    4: "v",
    5: "D",
    6: "<",
    7: ">",
    8: "h",
    9: "*",
    10: "+",
    11: "x",
}
LINES = {
    0: "-",
    1: (0, (4, 2.5)),
    2: (0, (0.9, 1.6)),
    3: (0, (5, 2, 1, 2)),
    4: (0, (7, 3)),
    5: (0, (2, 3)),
    -1: "None",
}


def fmt(txt):
    return re.sub(
        r"(?<![a-zA-Z])([a-zA-Z0-9]+)([_^])\{([^{}]+)\}",
        lambda q: "$" + q[1] + q[2] + "{" + q[3] + "}$",
        str(txt),
    ).replace("π", r"$\pi$")


def tox(txt):
    return fmt(txt).replace("−", "-")


def cmap(m):
    return ListedColormap(np.array(PALETTES[spec["palettes"][m.palette]]["rgb"]) / 255)


def draw_fig(c, out):
    path = out / "figure_python"
    b = c.py / c.px
    physical = c.px / 600.0
    r = physical * 72 / 1000
    fig = plt.figure(figsize=(physical, c.py / 600.0), dpi=150)
    axes = []
    for n, p in enumerate(c.panels):
        x, y, w, h = p.box
        opts = p.options

        def rect(x, y, w, h):
            return (x / 1000.0, 1 - (y + h) / c.h, w / 1000.0, h / c.h)

        surface = opts.get("three_d", False)
        if surface:
            ax = fig.add_axes(rect(x - 20, y - 24, w + 55, h + 45), projection="3d")
        else:
            ax = fig.add_axes(rect(x, y, w, h))
        if not p.small:
            axes.append(ax)

        def text(a, b, txt, fs=15, ha="center", va="center", col=K, rot=0, white=False, z=600):
            return fig.text(
                a / 1000,
                1 - b / c.h,
                fmt(txt),
                fontsize=fs * r,
                ha=ha,
                va=va,
                rotation=rot,
                color=col,
                linespacing=1.08,
                zorder=z,
                bbox={"boxstyle": "square,pad=.05", "facecolor": "white", "edgecolor": "none"}
                if white
                else None,
            )

        if not surface:
            for k in ["x", "y"]:
                t = getattr(p, k + "ticks")
                labs = getattr(p, k + "labels")
                if getattr(p, k + "log"):
                    getattr(ax, "set_" + k + "scale")("log")
                getattr(ax, "set_" + k + "ticks")(
                    t, labels=[tox(i) for i in (numbers(t) if labs is None else labs)]
                )
                getattr(ax, "set_" + k + "lim")(*getattr(p, k + "lim"))
                getattr(ax, k + "axis").set_minor_locator(NullLocator())
            ax.tick_params(
                length=(2.8 if p.small else 4) * r,
                width=0.9 * r / SCALE,
                pad=(2 if p.small else 3) * r,
                labelsize=p.fs * r,
                direction="out",
                top=False,
                right=False,
            )
            for sp in ax.spines.values():
                sp.set_linewidth((0.80 if p.small else 1) * r / SCALE)
                sp.set_zorder(400)
            if p.hide:
                ax.set_axis_off()
        handles = {}
        m = p.field
        if m is not None:
            cm = cmap(m)
            lo, hi = m.levels[0], m.levels[-1]
            norm = Normalize(lo, hi, clip=True)
            if m.kind == "surface":
                xx, yy = np.meshgrid(m.x, m.y)
                ax.plot_surface(
                    xx,
                    yy,
                    m.z,
                    rstride=1,
                    cstride=1,
                    cmap=cm,
                    norm=norm,
                    linewidth=0,
                    antialiased=False,
                    shade=False,
                    rasterized=True,
                )
                ax.set(
                    xlim=p.xlim,
                    ylim=p.ylim,
                    zlim=m.kw["zlim"],
                    xticks=p.xticks,
                    yticks=p.yticks,
                    zticks=[5, 15, 25],
                )
                ax.set_box_aspect((1, 1, 0.73), zoom=1.1)
                ax.view_init(elev=26, azim=-57)
                ax.tick_params(pad=-2.5, labelsize=12 * r)
                for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
                    axis.set_pane_color((1, 1, 1, 0))
                    axis._axinfo["grid"]["linewidth"] = 0.2
                ax.set_xlabel(fmt(p.xlabel), labelpad=-3, fontsize=14 * r)
                ax.set_ylabel(fmt(p.ylabel), labelpad=-3, fontsize=14 * r)
                ax.set_zlabel(m.title, labelpad=-4, fontsize=14 * r)
                text(x + w / 2, 19, p.title, p.ts, "center")
            elif m.kind != "points":
                dx = (m.x[1] - m.x[0]) * 0.5
                dy = (m.y[1] - m.y[0]) * 0.5
                im = ax.imshow(
                    np.ma.masked_invalid(m.z),
                    origin="lower",
                    aspect="auto",
                    extent=[m.x[0] - dx, m.x[-1] + dx, m.y[0] - dy, m.y[-1] + dy],
                    cmap=cm,
                    norm=norm,
                    interpolation="bilinear" if m.kind == "contour" else "nearest",
                    interpolation_stage="data",
                    zorder=-1,
                )
                ax.set_xlim(*p.xlim)
                ax.set_ylim(*p.ylim)
            if m.kind != "surface":
                cw = 9
                cx = x + w + 9
                ca = fig.add_axes(rect(cx, y, cw, h), label="<colorbar_" + str(n) + ">")
                levels = m.levels
                ca.imshow(
                    np.linspace(lo, hi, 256).reshape(256, 1),
                    extent=(0, 1, lo, hi),
                    origin="lower",
                    aspect="auto",
                    cmap=cm,
                    norm=norm,
                    interpolation="nearest",
                )

                def clabel(q):
                    if m.kw.get("log"):
                        if m.kind == "polar" or (m.kind == "cells" and hi > 4):
                            return "10^{" + str(int(round(q))) + "}"
                        return f"{10.0**q:.0f}"
                    return f"{q:.{m.kw.get('dec', 0)}f}" if q else "0"

                tick = (
                    levels
                    if len(levels) < 4
                    or levels[-1] - levels[-2] > 0.28 * (levels[1] - levels[0])
                    else levels[:-1]
                )
                ca.set(xticks=[], yticks=tick)
                ca.set_yticklabels(list(map(lambda v: fmt(clabel(v)), tick)))
                ca.yaxis.tick_right()
                ca.tick_params(length=3 * r, pad=3 * r, labelsize=12.8 * r, width=0.64 * r)
                for sp in ca.spines.values():
                    sp.set_linewidth(0.62 * r)
                text(x + w + m.kw.get("title_offset", 68), y + h / 2, m.title, 14.45, rot=90)
        for k, s in enumerate(p.lines):
            LW, MS = s.lw / SCALE, s.ms / SCALE
            z = 5 + k
            a = s.x
            b = s.y
            co = s.col
            if s.kind == "band":
                ax.fill_between(
                    a, s.kw["low"], b, color=co, edgecolor=co, linewidth=0, zorder=z
                )
                handles[id(s)] = Patch(facecolor=co, edgecolor="none")
                continue
            if s.kind == "floor":
                ax.plot(
                    a, b, np.zeros_like(a), color=co, ls=LINES[s.style], lw=LW * r, zorder=z
                )
            if s.kind == "mapped":
                ax.scatter(
                    a,
                    b,
                    c=s.kw["z"],
                    s=(MS * s.sf * r) ** 2,
                    cmap=cm,
                    norm=norm,
                    linewidths=0,
                    zorder=z,
                )
                continue
            if s.kind != "floor":
                linew = LW * r if s.style >= 0 else 0.0
                ax.plot(
                    a,
                    b,
                    color=co,
                    marker="None" if s.mark else MARK[s.marker],
                    ls=LINES[s.style],
                    markersize=MS * s.sf * r,
                    lw=linew,
                    markevery=s.mark,
                    mfc="white" if s.kw.get("open") else co,
                    mec=co,
                    mew=0.65 * r,
                    zorder=z,
                    rasterized=s.kind == "scatter" and a.size >= 15000,
                )
                if s.mark:
                    ax.plot(
                        a[s.mark],
                        b[s.mark],
                        ls="none",
                        marker=MARK[s.marker],
                        ms=MS * s.sf * r,
                        mfc="white" if s.kw.get("open") else co,
                        mec=co,
                        mew=0.65 * r,
                        zorder=180 + k,
                        antialiased=True,
                    )
            handles[id(s)] = Line2D(
                [],
                [],
                color=co,
                ls=LINES[s.style],
                lw=LW * r,
                marker=MARK[s.marker],
                markersize=MS * min(s.sf, 1.0) * r,
                mfc="white" if s.kw.get("open") else co,
                mec=co,
                mew=0.6 * r,
            )
        if surface:
            p.key(p.lines, (x + 177, 49), 3, 13.7, gap=3)
            text(x - 20, 49, "Threshold", 13.7, "left")
        else:
            if p.title:
                text(x + w / 2, y - p.tgap, p.title, p.ts, "center")
            if p.xlabel:
                text(x + w / 2, y + h + p.xgap + 3, p.xlabel, p.ls)
            if p.ylabel:
                text(x - p.ygap, y + h / 2, p.ylabel, p.ls, rot=90)
        for v in p.texts:
            text(v.x, v.y, v.text, v.fs, v.ha, v.va, v.col, white=v.kw.get("white", False))
        for k in p.keys:
            items = k.items
            indices = [ii for j in range(k.cols) for ii in range(j, len(items), k.cols)]
            select = [handles[id(items[ii])] for ii in indices]
            loc = (
                {
                    ("top", "left"): "upper left",
                    ("bottom", "left"): "lower left",
                    ("top", "right"): "upper right",
                    ("bottom", "right"): "lower right",
                    ("top", "center"): "upper center",
                    ("bottom", "center"): "lower center",
                    ("center", "left"): "center left",
                    ("center", "right"): "center right",
                }
            ).get((k.va, k.ha), "center")
            fig.legend(
                select,
                [fmt(items[ii].label) for ii in indices],
                loc=loc,
                bbox_to_anchor=(k.x / 1000, 1 - k.y / c.h),
                edgecolor="none",
                framealpha=1,
                frameon=k.kw.get("white", False),
                borderaxespad=0,
                fontsize=k.fs * r,
                ncol=k.cols,
                columnspacing=k.kw.get("gap", 3.0) * 0.26,
                handletextpad=0.35,
                handlelength=1.75,
                borderpad=0.08,
                labelspacing=0.2,
            )
    fig.canvas.draw()
    fig.savefig(path.with_suffix(".pdf"), dpi=600)
    fig.savefig(path.with_suffix(".svg"), dpi=600)
    fig.savefig(path.with_suffix(".png"), dpi=600)
    plt.close(fig)
    with Image.open(path.with_suffix(".png")) as f:
        pix = f.size
        dpi = f.info["dpi"]
    doc = pymupdf.open(path.with_suffix(".pdf"))
    page = doc[0]
    pdf_fonts = [v[3] for v in page.get_fonts()]
    page.get_pixmap(
        matrix=pymupdf.Matrix(1060 / page.rect.width, 1060 / page.rect.width)
    ).save(str(out / "proof_python.png"))
    svg = path.with_suffix(".svg").read_text(encoding="utf8")
    info = dict(
        size=pix,
        dpi=dpi,
        fonts=pdf_fonts,
        svg_text=svg.count("<text"),
        page_points=list(page.rect),
        font_available="Euclid" in svg,
        readable_pdf=len(page.get_text().strip()) > 0,
    )
    assert (
        info["font_available"]
        and info["svg_text"]
        and info["readable_pdf"]
        and np.max(abs(np.array(pix) - [c.px, c.py])) <= 1
    )
    dump(out / "python.json", info)
    print(c.name, pix, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("output", type=Path)
    a.add_argument("number", nargs="+")
    args = a.parse_args()
    for name in args.number:
        c = figure(int(name) if name.isdigit() else name)
        out = args.output / c.name
        out.mkdir(parents=True, exist_ok=True)
        if (out / "figure_python.pdf").exists():
            raise FileExistsError(out)
        dump(out / "sources.json", c.describe())
        draw_fig(c, out)
