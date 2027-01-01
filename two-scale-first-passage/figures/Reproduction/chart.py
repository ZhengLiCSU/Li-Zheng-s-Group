"""Shared numerical specifications. Coordinates on the drawing page are in units of 1/1000 page width, from top left."""

from pathlib import Path
from types import SimpleNamespace as Obj
import hashlib, json, math
import numpy as np
from scipy.io import loadmat
import contourpy

ROOT = Path(__file__).resolve().parent
spec = json.loads((ROOT / "visual_spec.json").read_text(encoding="utf-8-sig"))
K, R, B = spec["data_colors"]
W = "#FFFFFF"
H = "#EAEAEA"
GREY = "#888888"
LITE = "#B8B8B8"
COL = (K, R, B, K, B, R)
SYM = (1, 2, 3, 4, 5, 6)
DASH = (0, 1, 2, 3, 4, 0)
HF = ["HF", "LF", "LF + NN"]
PROB = ["10^{-3}", "10^{-4}", "10^{-5}"]
Z1 = "z_{1}"
Z2 = "z_{2}"
RMS = "Relative RMSE (%)"

NT = ["2048", "4096", "8192"]


def vec(a):
    return np.asarray(a, dtype=np.float64).reshape(-1)


def rrmse(ratio, axis=0):
    return np.mean((np.asarray(ratio) - 1.0) ** 2, axis=axis) ** 0.5 * 100


def stairs(x, y):
    x = vec(x)
    y = vec(y)
    assert x.size == y.size
    return np.repeat(x, 2)[1:], np.repeat(y, 2)[:-1]


def contours(x, y, v, levels):
    cn = contourpy.contour_generator(x=vec(x), y=vec(y), z=v, name="serial")

    def chunks(a):
        pts = cn.lines(float(a))
        return (
            np.vstack([np.vstack([m, [np.nan, np.nan]]) for m in pts])[:-1]
            if pts
            else np.empty((0, 2))
        )

    return [chunks(q) for q in levels]


def pct(a, b):
    return 100 * (np.asarray(a) / b - 1)


def numbers(t):
    return [f"{x:.11g}" for x in t]


def positions(lim, tick, log=False):
    if tick is None:
        return []
    if np.ndim(tick):
        return list(map(float, tick))
    if not tick:
        return []
    mn, mx = sorted(lim)
    if log:
        mn, mx = np.log10([mn, mx])
    vals = tick * np.arange(
        math.ceil(mn / tick - 1e-9), math.floor(mx / tick + 1e-9) + 1, dtype=float
    )
    return list(10**vals if log else vals)


def marker_ids(v, n):
    if v is None:
        return []
    if isinstance(v, (int, np.integer)):
        return list(range(0, n, int(v)))
    return [int(i) for i in v if 0 <= i < n]


class Chart:
    def __init__(self, num):
        self.id = num
        key = str(num)
        src, self.px, self.py = spec["sources"][key]
        self.h = 1000 * self.py / self.px
        self.name = f"Fig{num:02d}" if isinstance(num, int) else str(num)
        self.path = ROOT / "data" / (f"F{src:02d}.mat" if isinstance(src, int) else str(src))
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.desc = spec["fields"][key]
        if self.path.suffix == ".mat":
            self.d = Obj(
                **{
                    k: v
                    for k, v in loadmat(self.path, squeeze_me=True).items()
                    if not k.startswith("__")
                }
            )
        else:
            self.d = Obj(**dict(np.load(self.path)))
        self.panels = []
        self.meta = []
        self.extra = {}
        self.records = []

    def add(self, *args, **kw):
        a = Panel(self, *args, **kw)
        self.panels.append(a)
        return a

    def describe(self):
        info = []
        for p in self.panels:
            info.append(
                dict(
                    title=p.title,
                    box=p.box,
                    xlim=p.xlim,
                    ylim=p.ylim,
                    xscale=p.xlog,
                    yscale=p.ylog,
                    xp=p.xticks,
                    yp=p.yticks,
                    xlabel=p.xlabel,
                    ylabel=p.ylabel,
                    inset=p.small,
                    labels=[v.text for v in p.texts],
                    legend=[[s.label for s in g.items] for g in p.keys],
                    series=[
                        dict(
                            label=s.label,
                            kind=s.kind,
                            role=s.role,
                            n=int(s.x.size),
                            finite=int(np.isfinite(s.y).sum()),
                            lw=s.lw,
                            ms=s.ms,
                            marker=s.marker,
                            color=s.col,
                            style=s.style,
                            zoom=s.zoom,
                            sf=s.sf,
                        )
                        for s in p.lines
                    ],
                    map=None
                    if p.field is None
                    else dict(
                        name=p.field.title,
                        palette=p.field.palette,
                        kind=p.field.kind,
                        size=p.field.z.shape,
                        levels=p.field.levels,
                    ),
                )
            )
        return dict(
            figure=self.name,
            width=self.px,
            height=self.py,
            scientific_content=self.desc,
            source=self.path.name,
            sha256=self.digest,
            notes=self.meta,
            panels=info,
        )


class Panel:
    def __init__(
        self, c, box, title, xlabel, ylabel, xlim, ylim, xtick=None, ytick=None, **kw
    ):
        self.c = c
        self.box = list(map(float, box))
        self.x, self.y, self.w, self.h = self.box
        self.title = title
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.xlim = list(map(float, xlim))
        self.ylim = list(map(float, ylim))
        self.xlog = bool(kw.get("xlog", False))
        self.ylog = bool(kw.get("ylog", False))
        self.xticks = positions(self.xlim, xtick, self.xlog)
        self.yticks = positions(self.ylim, ytick, self.ylog)
        self.xlabels = kw.get("xlabs", None)
        self.ylabels = kw.get("ylabs", None)
        self.small = bool(kw.get("small", False))
        self.fs = kw.get("fs", 11.6 if self.small else spec["tick"])
        self.ts = kw.get("ts", spec["panel_title"])
        self.ls = kw.get("ls", spec["axis_title"])
        self.ygap = kw.get("ygap", 52)
        self.xgap = kw.get("xgap", 34)
        self.tgap = kw.get("tgap", 22)
        self.hide = kw.get("hide", False)
        self.options = kw
        self.lines = []
        self.keys = []
        self.texts = []
        self.field = None
        if self.xlabels is not None:
            assert len(self.xticks) == len(self.xlabels)
        if self.ylabels is not None:
            assert len(self.yticks) == len(self.ylabels)
        assert min(self.xlim) > 0 or not self.xlog
        assert min(self.ylim) > 0 or not self.ylog

    def point(self, x, y, unit="data"):
        if unit == "page":
            return x, y

        def scale(x, lim, lg):
            if lg:
                a, b = np.log10(lim)
                v = np.log10(x)
            else:
                a, b = lim
                v = x
            return (v - a) / (b - a)

        if unit == "data":
            x = scale(x, self.xlim, self.xlog)
            y = scale(y, self.ylim, self.ylog)
        return self.x + self.w * x, self.y + self.h * (1 - y)

    def curve(self, x, y, label="", col=K, marker=0, style=0, mark=None, **kw):
        a, b = vec(x), vec(y)
        assert a.size == b.size and a.size > 0, (label, a.shape, b.shape)
        if not np.isfinite(np.c_[a, b]).all():
            if np.isinf(a).any() or np.isinf(b).any():
                raise ValueError(label)
        pts = None if mark is None else marker_ids(mark, len(a))
        if pts is not None and not pts:
            marker = 0
            pts = None
        series = Obj(
            x=a,
            y=b,
            col=col,
            label=label,
            marker=int(marker),
            style=int(style),
            mark=pts,
            kind=kw.pop("kind", "line"),
            sf=kw.pop("sf", 1.0),
            role=kw.pop("role", "data"),
            zoom=bool(kw.get("zoom", False)),
            kw=kw,
        )
        self.lines.append(series)
        return series

    def dots(self, x, y, label="", col=K, marker=2, sf=1.0, **kw):
        return self.curve(x, y, label, col, marker, style=-1, sf=sf, kind="scatter", **kw)

    def aux(self, x, y, col=K, style=1, label="", **kw):
        return self.curve(x, y, label, col, 0, style, role="guide", **kw)

    def hline(self, y, col=K, style=1, label="", x=None):
        return self.aux(self.xlim if x is None else x, [y, y], col, style, label)

    def vline(self, x, col=K, style=1, label="", y=None):
        return self.aux([x, x], self.ylim if y is None else y, col, style, label)

    def rect(self, x1, x2, y1, y2, col=K, style=2):
        return self.aux([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], col, style)

    def zone(self, x, low, high, col=H, label=""):
        u = vec(x)
        return self.curve(
            u,
            np.broadcast_to(high, u.shape),
            label,
            col,
            kind="band",
            role="band",
            low=np.broadcast_to(low, u.shape).copy(),
        )

    def fieldmap(self, x, y, z, palette, levels, title, kind="contour", **kw):
        x = vec(x)
        y = vec(y)
        z = np.array(z, float)
        assert z.shape == (len(y), len(x)), (z.shape, len(y), len(x))
        for grid in (x, y):
            assert np.allclose(np.diff(grid), grid[1] - grid[0], atol=2e-10)
        self.field = Obj(
            x=x,
            y=y,
            z=z,
            palette=palette,
            levels=list(map(float, levels)),
            title=title,
            kind=kind,
            kw=kw,
        )
        return self.field

    def shade(self, x, y, z, palette, levels, title, sf=0.72, **kw):
        s = self.dots(x, y, "", K, 2, sf=sf)
        self.field = Obj(
            x=vec(x),
            y=vec(y),
            z=vec(z),
            palette=palette,
            levels=list(map(float, levels)),
            title=title,
            kind="points",
            kw=kw,
        )
        s.kind = "mapped"
        s.kw["z"] = vec(z)
        return s

    def text(self, x, y, text, size=14, col=K, ha="left", va="center", unit="data", **kw):
        X, Y = self.point(x, y, unit)
        n = Obj(x=X, y=Y, text=text, fs=size, col=col, ha=ha, va=va, kw=kw)
        self.texts.append(n)
        return n

    def key(self, items, pos="nw", cols=1, fs=13, **kw):
        if isinstance(pos, str):
            x = 0.5 if "w" not in pos and "e" not in pos else 0.026 if "w" in pos else 0.974
            y = 0.5 if "n" not in pos and "s" not in pos else 0.966 if "n" in pos else 0.034
            X, Y = self.point(x, y, "axes")
            ha = "left" if x < 0.5 else "right" if x > 0.5 else "center"
            va = "top" if y > 0.5 else "bottom" if y < 0.5 else "center"
        else:
            X, Y = pos
            ha = "center"
            va = "center"
        k = Obj(
            items=list(items),
            cols=cols,
            fs=fs,
            x=X,
            y=Y,
            ha=kw.pop("ha", ha),
            va=kw.pop("va", va),
            kw=kw,
        )
        self.keys.append(k)
        return k

    def zoom(self, box, xlim, ylim, xtick, ytick, lines, link=None, **kw):
        self.rect(*xlim, *ylim, style=2)
        if link:
            for (x, y), (u, v) in link:
                self.aux([x, u], [y, v], K, 2)
        z = self.c.add(box, "", "", "", xlim, ylim, xtick, ytick, small=True, **kw)
        for s in lines:
            z.curve(
                s.x,
                s.y,
                s.label,
                s.col,
                s.marker,
                s.style,
                s.mark,
                kind=s.kind,
                sf=kw.get("zoom_sf", 0.68) if s.marker else 1.0,
                role=s.role,
                zoom=True,
                source=s,
            )
        return z


def figure(num):
    c = Chart(num)
    if num in (5, 6, 7, 11, 12, 15, 18, 19, 20):
        from results import draw
    elif num == 4:
        from analytical import draw
    elif num <= 12:
        from duffing import draw
    else:
        from building import draw
    draw(c)
    for p in c.panels:
        for s in p.lines:
            s.lw = spec["line_width_pt"]
            s.ms = spec["symbol_size_pt"]
            if s.kind in ("scatter", "mapped"):
                s.ms = 9.0 if num in (8, 9, 16, 17) else 8.0
            elif s.role == "guide":
                s.lw = 1.3 if s.col in (K, R, B) else 1.1
                if num in (6, 11, 18, 19) and s.col in (R, B):
                    s.lw = 1.6
            elif s.kind == "line":
                if s.mark is not None or num in (4, 8, 9, 14, 17):
                    s.mark = None
                    s.marker = 0
                    if s.col in (K, R, B):
                        j = COL.index(s.col)
                        s.style = [0, 1, 3][j]
                        s.lw = ([2.4, 1.8, 1.7] if num in (4, 8, 9, 14) else [1.9, 1.8, 1.8])[
                            j
                        ]
                        if num == 14 and p.small:
                            s.lw = [1.9, 1.6, 1.6][j]
                        if num == 8 and p.title.startswith("(i)"):
                            s.style = [0, 0, 1][j]
                if num == 12 and p.title.startswith("(c)"):
                    if s.label == "Two scales":
                        s.col = R
                        s.style = 1
                        s.marker = 2
                    if s.label == "Refine all":
                        s.col = B
                        s.style = 3
                        s.marker = 3
                    if s.label.startswith("Omit"):
                        s.style = 2
    for p in c.panels:
        for s in p.lines:
            if s.kind != "line":
                continue
            if s.role == "guide":
                s.lw = 1.4 if s.lw == 1.6 else min(s.lw, 1.2)
            else:
                s.lw = 1.6
                if p.small:
                    s.lw = 1.5
                if num == 9 and p.title.startswith("(c)"):
                    s.lw = 1.4
                    s.style = 0
    return c


def dump(file, obj):
    Path(file).write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v),
        ),
        encoding="utf8",
    )
