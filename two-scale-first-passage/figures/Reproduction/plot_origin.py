"""Build an editable OriginPro project directly from numerical data.
Run one id per external process. No existing Origin session or document is used.
"""

from chart import *
import sys, re, os, math, time, argparse, collections
from instance import project
from PIL import Image
import pymupdf

SCALE = 1.14


def lt(text):
    t = re.sub(
        r"([_^])\{([^{}]*)\}",
        lambda q: "\\" + ("+" if q[1] == "^" else "-") + "(" + q[2] + ")",
        str(text),
    )
    t = re.sub(r"(?<![A-Za-z])z(?=\\-)", r"\\i(z)", t)
    return t.replace("π", r"\g(p)").replace("\n", "\r\n")


def plotted_values(m):
    if not m.kw.get("log"):
        return m.z
    v = np.power(10.0, m.z)
    if m.kind == "cells":
        assert np.nanmax(np.abs(v - np.rint(v))) < 1.0e-8
        return np.rint(v)
    return v


def native_levels(m):
    lo = m.levels[0]
    hi = m.levels[-1]
    if m.kw.get("log"):
        return np.geomspace(10.0**lo, 10.0**hi, 241)
    return np.linspace(lo, hi, 241)


def readable(data):
    a = np.asarray(data, dtype=float).copy()
    a[a == -1.23456789e-300] = np.nan
    return a


def check_numeric(original, got):
    x = vec(original)
    y = readable(got).ravel()
    if len(y) < len(x) and np.isnan(x[len(y) :]).all():
        y = np.r_[y, np.full(len(x) - len(y), np.nan)]
    if len(y) < len(x) or not np.allclose(
        x, y[: len(x)], rtol=3e-12, atol=1e-16, equal_nan=True
    ):
        raise ValueError(
            f"Origin data mismatch. Expected {len(x)}, read {len(y)} values. First entries {x[:4]}, {y[:4]}"
        )
    finite = np.isfinite(x)
    return [
        int(len(x)),
        int(finite.sum()),
        float(np.max(np.abs(x[finite] - y[: len(x)][finite]), initial=0)),
    ]


class Project:
    def __init__(self, op, c, out):
        self.o = op
        self.c = c
        self.out = out
        if c.id == 4 and len(c.panels) == 6:
            # The native color scales have different text widths from their Python counterparts.
            # Center the middle plot on the first and last frame origins in the Origin layout.
            a, b, d = c.panels[:3]
            b.x = b.box[0] = 0.5 * (a.x + d.x)
        self.sf = SCALE
        self.font = int(op.lt_float("font(Euclid)"))
        if self.font <= 1:
            raise RuntimeError("Euclid is required.")
        self.cols = []
        self.mats = []
        self.sheets = {}
        self.bindings = {}
        self.layers = []
        self.pages = []
        self.labels = []
        self.refs = {}
        self.style = []
        self.page_names = []
        self.draw_origin = (0, 0)
        self.project_path = out / "figure_origin.opju"
        self.native = op.lt_float("@V")
        self.g = None

    def put(self, w, vals, lname, axis, desc="", istext=False):
        ss = w.lt_range(False)
        self.sheets.setdefault(ss, 0)
        idx = self.sheets[ss]
        self.sheets[ss] += 1
        val = list(map(str, vals)) if istext else vec(vals)
        if istext:
            from originpro.config import po

            if w.cols <= idx:
                w.cols = idx + 1
            w.obj[idx].SetDataFormat(po.DF_TEXT)
        w.from_list(
            idx, val if istext else val.tolist(), lname=lname, axis=axis, comments=desc
        )
        self.cols.append((ss, idx, val, istext, lname))
        return idx

    def new_matrix(self, label, x, y, z):
        ms = self.o.new_sheet("m", lname=label)
        ms.from_np(np.array(z, dtype=np.float64, order="C"))
        ms.xymap = (float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))
        self.mats.append((ms.lt_range(False), z, tuple(map(float, ms.xymap))))
        return ms

    def prepare(self):
        b = self.o.new_book("w", lname=self.c.name + " | source coordinates")
        for j, p in enumerate(self.c.panels):
            w = b[0] if not j else b.add_sheet()
            w.name = f"Axis{j + 1:02d}"
            p.worksheet = w
            p.datasets = {}
            for ax in "xy":
                labs = getattr(p, ax + "labels")
                if labs:
                    self.put(w, getattr(p, ax + "ticks"), ax.upper() + " ticks", "X")
                    idx = self.put(
                        w, [lt(s) for s in labs], ax.upper() + " labels", "Y", istext=True
                    )
                    p.datasets[ax] = w.lt_range(False) + f"!col({idx + 1})"
            for i, s in enumerate(p.lines):
                if "source" in s.kw:
                    self.bindings[id(s)] = self.bindings[id(s.kw["source"])]
                    continue
                label = s.label or ("Axis guide" if s.role == "guide" else f"Data {i + 1}")
                js = self.put(
                    w,
                    s.x,
                    (p.xlabel or "X") + " | " + str(i + 1),
                    "X",
                    "Figure coordinates from " + self.c.path.name,
                )
                iy = self.put(w, s.y, label, "Y", p.ylabel or s.kind)
                if s.kind == "band":
                    self.put(w, s.kw["low"], label + " lower edge", "Y", p.ylabel)
                if s.kind == "mapped":
                    self.put(w, s.kw["z"], p.field.title, "Z")
                if s.kind == "floor":
                    self.put(w, np.zeros_like(s.x), "Projection level", "Z")
                self.bindings[id(s)] = (w, js, iy)
                if s.mark:
                    self.put(w, s.x[s.mark], (p.xlabel or "X") + " marked positions", "X")
                    self.put(
                        w,
                        s.y[s.mark],
                        label + " markers",
                        "Y",
                        "Subset of original curve coordinates, used for markers only.",
                    )
            m = p.field
            if m and m.kind != "points":
                m.sheet = self.new_matrix(
                    f"{self.c.name} | {m.title}", m.x, m.y, plotted_values(m)
                )
                if m.kind == "polar":
                    self.new_matrix(
                        "Original polar cells | angle versus radius",
                        self.c.d.theta,
                        self.c.d.radius,
                        self.c.d.display_mass,
                    )
        self.note = self.o.new_notes("DataSource")
        self.note.text = "\r\n".join(
            [
                self.c.name + " | " + self.c.desc,
                "Input file    " + self.c.path.name,
                "SHA-256    " + self.c.digest,
                "All plotted observations come from the source arrays. Local views use the same columns as the parent axes. Interpolated color fills are visual aids only.",
                "The black, red and blue traces distinguish continuous histories by line style and separate configurations by symbols. Separate scatter layers scale the markers of dense point sets.",
                "All original input data are provided with the reproduction code.",
                *self.c.meta,
            ]
        )

    def page(self, width, height, name, template="Origin"):
        self.g = self.o.new_graph(template=template, lname=name)
        g = self.g
        self.page_names.append(g.name)
        g.set_int("kar", 0)
        g.set_int("aa", 1)
        self.u = g.get_float("resx") / 72.0
        self.s = self.u * self.sf
        g.set_float("width", round(width * self.s))
        g.set_float("height", round(height * self.s))
        actual = [g.get_float("width"), g.get_float("height")]
        if max(abs(actual[i] - z * self.s) for i, z in enumerate([width, height])) > 2:
            raise ValueError("Page size was locked.")
        self.pages.append([g.name, actual, [width, height], self.s])
        self.started = False
        return g

    def geom(self, l, p, sf, hidden=False, extra=False):
        x, y, w, h = p.box
        x -= self.draw_origin[0]
        y -= self.draw_origin[1]
        l.activate()
        l.lt_exec(
            f"layer.matmaxptsenabled=0;layer.maxpts=0;layer.fixed=1;layer.factor={sf:.9g};layer.unit=6;layer.left={x * self.sf:.7f};layer.top={y * self.sf:.7f};layer.width={w * self.sf:.7f};layer.height={h * self.sf:.7f};"
        )
        if extra:
            l.set_int("color", 0)
        if p.small and not extra:
            l.set_int("color", self.o.ocolor(W))
        self.layers.append(
            dict(
                page=self.g.name,
                idx=l.index(),
                box=[x, y, w, h],
                origin=p.title,
                factor=sf,
                auxiliary=extra,
                hidden=hidden,
                limits=p.xlim + p.ylim,
                kind="xy",
            )
        )

    def axes(self, l, p, sf, hidden):
        l.activate()
        for ax in "xy":
            limit = getattr(p, ax + "lim")
            log = getattr(p, ax + "log")
            t = getattr(p, ax + "ticks")
            labs = getattr(p, ax + "labels")
            ob = l.axis(ax)
            ob.scale = "log10" if log else "linear"
            ob.set_limits(*limit)
            cmd = "layer." + ax
            if not t or hidden:
                l.lt_exec(
                    f"{cmd}.showlabels=0;{cmd}.showaxes={0 if hidden else 3};{cmd}.ticks=0;{cmd}2.ticks=0;"
                )
            else:
                d = " ".join(numbers(t))
                l.lt_exec(
                    f'{cmd}.showaxes=3;{cmd}.showlabels=1;{cmd}.minorticks=0;{cmd}.ticklength={(2.8 if p.small else 4) * self.sf / sf:.3f};{cmd}.ticks=2;{cmd}2.ticks=0;{cmd}.ticksbydata$="{d}";'
                )
                if labs:
                    tp = 2 if np.array_equal(t, np.arange(1, len(t) + 1)) else 8
                    l.set_int(ax + ".label.type", tp)
                    l.set_str(ax + ".label.dataset", p.datasets[ax])
                l.lt_exec(
                    f"{cmd}.label.font=font(Euclid);{cmd}.label.pt={round(p.fs * self.sf / sf)};{cmd}.label.color=1;{cmd}.label.bold=0;"
                )
            if sf != 1:
                l.lt_exec(f"{cmd}.thickness={1 / sf:.4f};{cmd}2.thickness={1 / sf:.4f};")
        if hidden:
            l.lt_exec(
                "layer.x.showaxes=0;layer.y.showaxes=0;layer.x.showlabels=0;layer.y.showlabels=0;"
            )
        for name in ["legend", "xb", "yl", "xt", "yr"]:
            obj = l.label(name)
            if obj:
                obj.remove()
        l.lt_exec("layer.matmaxptsenabled=0;layer.maxpts=0;")
        self.layers[-1]["plots"] = len(l.plot_list())
        self.layers[-1]["xticks"] = l.get_str("x.ticksbydata")
        self.layers[-1]["yticks"] = l.get_str("y.ticksbydata")

    def label(
        self,
        l,
        text,
        x,
        y,
        fs=14,
        col=K,
        ha="left",
        va="center",
        rot=0,
        white=False,
        role="note",
    ):
        x = x - self.draw_origin[0]
        y = y - self.draw_origin[1]
        l.activate()
        obj = l.add_label(lt(text))
        obj.set_int("attach", 1)
        obj.set_int("font", self.font)
        obj.set_float("fsize", round(fs * self.sf))
        obj.set_int("color", self.o.ocolor(col))
        if white:
            raise ValueError("Text backgrounds must remain transparent")
        if rot:
            obj.set_float("rotate", rot)
        wa = obj.get_float("width") / self.s
        he = obj.get_float("height") / self.s
        left = x - {"left": 0, "center": 0.5, "right": 1}[ha] * wa
        top = y - {"top": 0, "center": 0.5, "bottom": 1}[va] * he
        obj.set_float("left", round(left * self.s))
        obj.set_float("top", round(top * self.s))
        self.labels.append(
            dict(
                g=self.g.name,
                L=l.index(),
                txt=text,
                role=role,
                box=[left, top, wa, he],
                requested=round(fs * self.sf),
                actual=obj.get_float("fsize"),
                font=obj.get_int("font"),
                name=obj.name,
            )
        )
        return obj

    def key(self, l, k):
        def entry(s):
            a, b = self.refs[id(s)]
            ref = f"{a}.{b}" if a != l.index() + 1 else f"{b}"
            return "\\l(" + ref + ") " + s.label

        sep = " " * int(max(1, round(k.kw.get("gap", 3))))
        rows = [
            sep.join(entry(s) for s in k.items[j : j + k.cols])
            for j in range(0, len(k.items), k.cols)
        ]
        self.label(
            l,
            "\n".join(rows),
            k.x,
            k.y,
            k.fs,
            K,
            k.ha,
            k.va,
            white=k.kw.get("white", False),
            role="legend",
        )

    def data(self, l, s, marker=False):
        w, x, y = self.bindings[id(s)]
        if marker:
            x += 2
            y += 2
        kind = (
            "s"
            if marker or s.kind in ["scatter", "mapped"]
            else "y"
            if s.marker and s.mark is None
            else "l"
        )
        obj = l.add_plot(w, colx=x, coly=y, type=kind)
        if obj is None:
            raise RuntimeError((s.label, s.kind))
        li = l.index() + 1
        ix = len(l.plot_list())
        if marker or not s.mark:
            self.refs[id(s)] = (li, ix)
        if s.kind == "band":
            side = l.add_plot(w, colx=x, coly=y + 1, type="l")
            obj.color = s.col
            side.color = s.col
            l.activate()
            obj.set_fill_area(self.o.ocolor(s.col), 9, self.o.ocolor(s.col))
        elif s.kind == "mapped":
            obj.symbol_kind = s.marker
            obj.set_cmd("-cse 102", "-cset 2", "-csf 102", "-csft 2")
        else:
            obj.color = s.col
            if s.style > 0 and kind != "s":
                obj.set_cmd(f"-d {int(s.style)}")
            if kind != "l":
                obj.symbol_kind = int(s.marker)
                if s.kw.get("open"):
                    obj.symbol_interior = 1
        if s.kind not in ("mapped", "band"):
            color = tuple(obj.color)
            if kind != "s":
                obj.set_float("line.width", s.lw)
            if kind != "l":
                obj.symbol_size = s.ms
            width = obj.get_float("line.width") if kind != "s" else None
            msize = obj.symbol_size if kind != "l" else None
            self.style.append(
                [li, ix, s.label, kind, color, width, msize, 1 if s.kw.get("open") else 0]
            )
            if s.col in (K, R, B):
                if color != tuple(bytes.fromhex(s.col[1:])):
                    raise ValueError(["Color mismatch", color, s.col])
            if width is not None and abs(width - s.lw) > 1e-6:
                raise ValueError("Line default differs from the visual specification")
            if msize is not None and abs(msize - s.ms) > 1e-6:
                raise ValueError("Marker default differs from the visual specification")
        return obj

    def colormap(self, l, q, m, p, sf):
        o = self.o
        l.activate()
        q.colormap = spec["palettes"][m.palette]
        levels = native_levels(m)
        q.zlevels = dict(minors=0, levels=levels.tolist())
        if not np.allclose(levels, q.zlevels["levels"], rtol=2e-9, atol=1e-15):
            raise ValueError("Inconsistent levels")
        if m.kind == "contour":
            q.set_cmd("-cmc 1")
            l.lt_exec(
                f"for(ii=1;ii<={len(levels)};ii++){{layer.cmap.line$(ii)=0;layer.cmap.label$(ii)=0;}};layer.cmap.lineAbove=0;layer.cmap.labelAbove=0;"
            )
        l.lt_exec("layer.cmap.colorMiss=17;")
        if m.kw.get("clip"):
            l.lt_exec(
                "layer.cmap.colorbelow=layer.cmap.color1;layer.cmap.colorAbove=layer.cmap.color$(layer.cmap.numcolors);"
            )
        sp = l.label("spectrum1")
        if not sp:
            l.lt_exec("spectrum;")
            sp = l.label("spectrum1")
        if not sp:
            raise ValueError("Native color scale missing")
        digits = m.kw.get("dec", 0)
        islog = m.kw.get("log", False)
        inc = m.kw.get("dlog", m.levels[1] - m.levels[0])
        display = 2 if islog and (m.kind == "polar" or m.levels[-1] > 4) else 1
        l.lt_exec(
            f"spectrum1.labels.autodisp=0;spectrum1.labels.font=font(Euclid);spectrum1.labels.fsize={round(12.8 * self.sf / sf)};spectrum1.labels.decplaces={digits};spectrum1.barthick=46;spectrum1.lgap=12;"
        )
        l.lt_exec(
            f'spectrum1.levels.major=3;spectrum1.levels.from={levels[0]:.14g};spectrum1.levels.to={levels[-1]:.14g};spectrum1.levels.type={2 if islog else 1};spectrum1.levels.inc=1;spectrum1.levels.inc$="{inc:.12g}";spectrum1.levels.minorticks=0;spectrum1.labels.numdisp={display};spectrum1.labels.decplaces={digits};'
        )
        x = p.x + p.w + 9 - self.draw_origin[0]
        y = p.y - self.draw_origin[1]
        sp.set_float("height", round(p.h * self.s))
        sp.set_float("left", round(x * self.s))
        sp.set_float("top", round(y * self.s))
        self.layers[-1]["field"] = dict(
            type=m.kind,
            readback=q.colormap,
            levels=levels.tolist(),
            transformed=islog,
            labels_font=o.lt_float("spectrum1.labels.font"),
            labels_size=o.lt_float("spectrum1.labels.fsize"),
        )

    def panel(self, p):
        m = p.field
        base_sf = 1.0
        if p.small:
            base_sf = 0.74
        if (
            p.lines
            and all(s.kind == "scatter" or s.role == "guide" for s in p.lines)
            and not m
        ):
            scales = set(s.sf for s in p.lines if s.kind == "scatter")
            if len(scales) == 1:
                base_sf = scales.pop()
        if m and m.kind == "points":
            base_sf = p.lines[0].sf
        # The drawing order of point layers follows the data order. All lines use the native template.
        groups = [(base_sf, [])]
        for s in p.lines:
            sf = s.sf if s.kind in ("scatter", "mapped") and not p.small else base_sf
            if abs(sf - groups[-1][0]) > 1e-6:
                if not groups[-1][1] and not m and s.kind == "scatter":
                    groups[-1] = (sf, [])
                else:
                    groups.append((sf, []))
            groups[-1][1].append(s)
        stack = []
        for j, (sf, lines) in enumerate(groups):
            l = self.g.add_layer() if self.started else self.g[0]
            self.started = True
            stack.append(l)
            self.geom(l, p, sf, p.hide or j > 0, j > 0)
            cm = None
            if not j and m and m.kind != "points":
                cm = l.add_mplot(m.sheet, z=0, type=226 if m.kind == "contour" else 105)
                l.rescale()
                self.colormap(l, cm, m, p, sf)
            for s in lines:
                obj = self.data(l, s)
                if s.kind == "mapped":
                    self.colormap(l, obj, m, p, sf)
            # Draw every selected marker after the curves, even when the curves coincide.
            for s in lines:
                if s.mark:
                    self.data(l, s, marker=True)
            self.axes(l, p, sf, p.hide or j > 0)
        l = stack[-1]
        if p.title:
            self.label(
                l, p.title, p.x + 0.5 * p.w, p.y - p.tgap, p.ts, ha="center", role="panel"
            )
        if p.xlabel:
            self.label(
                l,
                p.xlabel,
                p.x + p.w / 2,
                p.y + p.h + p.xgap + 3,
                p.ls,
                ha="center",
                role="xlabel",
            )
        if p.ylabel:
            self.label(
                l,
                p.ylabel,
                p.x - p.ygap,
                p.y + p.h / 2,
                p.ls,
                ha="center",
                rot=90,
                role="ylabel",
            )
        for v in p.texts:
            self.label(
                l, v.text, v.x, v.y, v.fs, v.col, v.ha, v.va, white=v.kw.get("white", False)
            )
        for k in p.keys:
            self.key(l, k)
        if m:
            self.label(
                l,
                m.title,
                p.x + p.w + m.kw.get("title_offset", 68),
                p.y + 0.5 * p.h,
                14.45,
                K,
                "center",
                rot=90,
                role="color-title",
            )
        return stack[0]

    def surface(self, p):
        o = self.o
        g = self.g
        l = g[0]
        m = p.field
        cm = l.add_mplot(m.sheet, z=0, type=103)
        l.rescale()
        cm.set_cmd("-b3m 0")
        cm.colormap = spec["palettes"][m.palette]
        cm.zlevels = dict(minors=35, levels=m.levels)
        l.lt_exec(
            "for(ii=1;ii<=217;ii++){layer.cmap.line$(ii)=0;layer.cmap.label$(ii)=0;};label -r spectrum1;"
        )
        for k, a in enumerate(p.lines):
            w, x, y = self.bindings[id(a)]
            b = l.add_plot(w, colx=x, coly=y, colz=y + 1, type=240)
            if b is None:
                raise RuntimeError("3D projection unavailable")
            b.set_cmd("-k 0", "-l 1", "-z 0.01", "-d 0", "-c " + str([1, 2, 4][k]))
            self.refs[id(a)] = (l.index() + 1, k + 2)
        l.lt_exec(
            "layer.matmaxptsenabled=0;layer.maxpts=0;layer.fixed=1;layer.factor=1;layer.unit=1;layer.width=80;layer.height=65;layer.top=26.8;layer.left=10;"
        )
        for ax, n, lim, title in zip(
            "xyz",
            ["xb", "yl", "zf"],
            [(-6, 6, 6), (-6, 6, 6), (0, 28, 10)],
            [r"\i(z)\-(1)", r"\i(z)\-(2)", "Peak response"],
        ):
            l.axis(ax).set_limits(*lim)
            l.set_int(ax + ".label.font", self.font)
            l.set_int(ax + ".label.pt", 16)
            l.lt_exec(f'{n}.text$="{title}";{n}.font=font(Euclid);{n}.fsize=18;')
        l.lt_exec(
            'zb.text$="Peak response";zf.text$="Peak response";zf.fsize=18;zf.font=font(Euclid);layer.z.ticksbydata$="5 15 25";'
        )
        if l.label("spectrum1"):
            l.label("spectrum1").remove()
        l.lt_exec(
            "layer.camera.azimuth=325;layer.camera.inclination=24;layer.camera.roll=0;doc -uw;"
        )
        self.layers.append(
            dict(
                page=g.name,
                idx=0,
                origin=p.title,
                kind="3D",
                limits=[-6, 6, -6, 6],
                plots=len(l.plot_list()),
            )
        )
        self.label(l, p.title, 250, 19, p.ts, ha="center", role="panel")
        l.lt_exec(
            'layer.x.showlabels=0;layer.y.showlabels=0;layer.z.showlabels=0;layer.x.ticksbydata$="-6 0 6";layer.y.ticksbydata$="-6 0 6";xb.show=0;yl.show=0;zf.show=0;zb.show=0;doc -uw;'
        )
        # Horizontal, editable text at the projected tick locations for this viewing angle.
        # Origin's automatic 3D text would tilt both variables and their signed ticks.
        for val, x, y in [
            (-6, 129, 273),
            (0, 172, 303),
            (6, 216, 345),
            (-6, 246, 345),
            (0, 305, 317),
            (6, 372, 291),
            (5, 125, 238),
            (15, 119, 185),
            (25, 114, 129),
        ]:
            self.label(l, str(val), x, y, 14.6, K, "center", role="3d-tick")
        self.label(l, p.xlabel, 134, 318, 17.4, K, "center", role="xlabel")
        self.label(l, p.ylabel, 338, 331, 17.4, K, "center", role="ylabel")
        self.label(l, "Peak response", 85, 184, 15.5, K, "center", rot=90, role="ylabel")
        self.label(l, "Threshold", 145, 50, 14.0, K, "center")
        for i, ss in enumerate(p.lines):
            self.label(l, ss.label, 220 + 66 * i, 50, 14.1, COL[i], "center", role="legend")

    def build(self):
        self.prepare()
        c = self.c
        o = self.o
        if "layout" in c.extra:
            for j, p in enumerate(c.panels):
                self.draw_origin = (500 * (j % 2), 0.5 * c.h * (j // 2))
                self.page(
                    500, c.h / 2, c.name + " " + p.title, "glcmap" if j == 0 else "Origin"
                )
                if not j:
                    self.surface(p)
                else:
                    self.panel(p)
            o.lt_exec("mg2layout option:=1 col:=2 row:=2 xgap:=0 ygap:=0 xmg:=0 ymg:=0;")
            from originpro.config import po

            pp = po.GetActivePage()
            self.layout = pp.GetName()
            if "Layout" not in type(pp).__name__:
                raise RuntimeError("Native sheet merge unavailable")
            o.lt_exec("page.aa=1;")
            self.pages.append(
                [
                    self.layout,
                    [o.lt_float("page.width"), o.lt_float("page.height")],
                    [1000, c.h],
                    self.s,
                ]
            )
        else:
            self.page(1000, c.h, c.name + " | First-passage probability")
            for p in c.panels:
                self.panel(p)
            self.g[0].activate()
        for n in self.page_names:
            page = o.find_graph(n)
            page.set_int("aa", 1)
            if page.get_int("aa") != 1:
                raise RuntimeError("Anti-aliasing unavailable on " + n)
            for l in page:
                for q in l.plot_list():
                    if q.get_int("aa") != 17:
                        q.set_int("aa", 17)
        if "layout" in c.extra:
            o.lt_exec(f"win -a {self.layout};page.aa=1;")
        else:
            self.g[0].activate()
        print(
            "built",
            c.name,
            len(self.layers),
            "layers",
            len(self.cols),
            "columns",
            len(self.mats),
            "matrices",
            flush=True,
        )

    def export(self):
        c = self.c
        result = {}
        for typ, stem, width in [
            ("png", "proof_origin", 1180),
            ("png", "figure_origin", c.px),
            ("pdf", "figure_origin", 0),
            ("svg", "figure_origin", 0),
        ]:
            fp = self.out / (stem + "." + typ)
            if typ == "svg" and (
                c.id in (6, 9, 16, 17) or sum(len(t[2]) for t in self.cols) > 150000
            ):
                continue
            if "layout" in c.extra:
                pngopts = f" tr1.Unit:=2 tr1.Width:={width}" if width else ""
                self.o.lt_exec(
                    f'expgraph -sw type:={typ} path:="{self.out}" filename:="{stem}" overwrite:=skip{pngopts};'
                )
            else:
                self.g.save_fig(str(fp), type=typ, width=width, replace=False)
            if not fp.is_file() or fp.stat().st_size < 512:
                raise ValueError("Export failed " + fp.name)
            result[fp.name] = fp.stat().st_size
            if typ == "png":
                with Image.open(fp) as img:
                    result[stem + "_size"] = list(img.size)
                    if abs(img.width - width) > 2 or abs(img.height - width * c.h / 1000) > 3:
                        raise ValueError("Incorrect page size " + str(img.size))
                    if max(b - a for a, b in img.convert("RGB").getextrema()) < 5:
                        raise ValueError("Blank print")
            if typ == "pdf":
                doc = pymupdf.open(fp)
                result["physical_pdf_size"] = list(doc[0].rect)
                result["fonts"] = [f[3] for f in doc[0].get_fonts()]
                doc.close()
        return result

    def readback(self):
        # Verify the persistent project, including every numeric column and matrix.
        o = self.o
        c = self.c
        if not o.open(str(self.project_path), readonly=True, asksave=False):
            raise RuntimeError("Could not reopen project")
        pages = {n: o.find_graph(n).get_int("aa") for n in self.page_names}
        if "layout" in c.extra:
            o.lt_exec(f"win -a {self.layout};")
            pages[self.layout] = int(o.lt_float("page.aa"))
        if not all(v == 1 for v in pages.values()):
            raise RuntimeError(f"Page anti-aliasing lost after save: {pages}")
        checks = []
        notes = o.find_notes("DataSource")
        if not notes or self.c.digest not in notes.text:
            raise ValueError("Source note did not persist")
        for ss, idx, values, istext, label in self.cols:
            w = o.find_sheet("w", ss)
            if not w:
                raise ValueError("Missing worksheet " + ss)
            if istext:
                got = w.to_list(idx)
                for u, v in zip(got[: len(values)], values, strict=True):
                    if str(u) != v and not np.isclose(
                        float(u), float(v), rtol=1.0e-10, atol=1.0e-14
                    ):
                        raise ValueError("Tick mismatch " + ss)
            else:
                try:
                    checks.append([ss, idx, label, *check_numeric(values, w.to_list(idx))])
                except Exception:
                    print(
                        "Column",
                        ss,
                        idx,
                        label,
                        "expected",
                        vec(values)[:8],
                        "read",
                        w.to_list(idx)[:8],
                    )
                    raise
        for ss, arr, mapxy in self.mats:
            m = o.find_sheet("m", ss)
            if not np.allclose(m.xymap, mapxy, atol=1.0e-10):
                raise ValueError("Matrix extent changed")
            checks.append([ss, 0, "Matrix", *check_numeric(arr, m.to_np2d())])
        for a in self.layers:
            g = o.find_graph(a["page"])
            l = g[a["idx"]]
            actual = [l.get_float(k) for k in ["x.from", "x.to", "y.from", "y.to"]]
            a["actual"] = actual
            a["speed"] = [l.get_int("maxpts"), l.get_int("matmaxptsenabled")]
            if any(a["speed"]):
                raise ValueError("Point reduction active")
            if "field" in a:
                obj = l.plot_list()[0]
                assert obj.colormap.casefold() == a["field"]["readback"].casefold()
                mode = obj.zlevels["levels"]
                assert np.allclose(mode, a["field"]["levels"], rtol=2e-9, atol=1e-15)
                a["field"]["levels_verified"] = len(mode)
            if a["kind"] == "xy":
                actual_rect = [
                    l.get_float(z) / self.sf for z in ["left", "top", "width", "height"]
                ]
                a["actual_rect"] = actual_rect
                if not np.allclose(actual_rect, a["box"], rtol=0, atol=0.18):
                    raise ValueError("Axis geometry changed " + str(a))
            a["n_saved"] = len(l.plot_list())
            a["aa_plots"] = [q.get_int("aa") for q in l.plot_list()]
            if not all(x == 17 for x in a["aa_plots"]):
                raise ValueError("Plot anti-aliasing lost after save")
            if a["plots"] != a["n_saved"]:
                raise ValueError("Reopened plot count " + str(a))
            if not np.allclose(a["limits"], actual, rtol=1.0e-6, atol=1.0e-12):
                raise ValueError("Reopened axes " + str(a))
            a["axis_font"] = [l.get_int(k + ".label.font") for k in ["x", "y"]]
        for v in self.labels:
            g = o.find_graph(v["g"])
            obj = g[v["L"]].label(v["name"])
            if not obj:
                raise ValueError("Missing label " + str(v))
            v["saved_rect"] = [
                obj.get_float(k) / self.s for k in ("left", "top", "width", "height")
            ]
            v["actual_font"] = obj.get_int("font")
            v["background"] = obj.get_int("background")
            if v["background"] == 4:
                raise ValueError("Opaque label background")
            if v["role"] == "panel":
                assert v["actual_font"] == self.font
                aa = [t for t in self.layers if t["page"] == v["g"] and t["idx"] == v["L"]][0]
                x, w = (
                    (0, 500)
                    if aa["kind"] == "3D"
                    else (aa["actual_rect"][0], aa["actual_rect"][2])
                )
                v["center_error"] = v["saved_rect"][0] + v["saved_rect"][2] / 2 - x - w / 2
                if abs(v["center_error"]) > 0.7:
                    print("Review title position", v["txt"], v["center_error"])
        return dict(status="pass", checked=checks, source_notes=True, anti_aliasing=pages)

    def run(self):
        audit = {
            "status": "incomplete",
            "engine": "OriginPro",
            "version": self.native,
            "font_id": self.font,
            "series": self.style,
            "pages": self.pages,
            "layers": self.layers,
            "labels": self.labels,
            "id": self.c.name,
        }
        try:
            self.build()
            if not self.o.save(str(self.project_path)):
                raise RuntimeError("Save failed")
            eaa = self.o.lt_float("@EAA")
            try:
                if eaa == 0:
                    self.o.lt_exec("@EAA=1;")
                audit["eaa_at_export"] = self.o.lt_float("@EAA")
                if audit["eaa_at_export"] != 1:
                    raise ValueError("Anti-aliased export not active")
                audit["output"] = self.export()
            finally:
                if eaa == 0:
                    self.o.lt_exec("@EAA=0;")
            audit["structure"] = self.readback()
            audit["status"] = "pass"
            print("checked", self.c.name, len(audit["structure"]["checked"]), flush=True)
        finally:
            dump(self.out / "origin.json", audit)


def render(output, number):
    c = figure(number)
    out = (Path(output) / c.name).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "figure_origin.opju").exists() or (out / "origin.json").exists():
        raise FileExistsError(out)
    if not (out / "figure_python.pdf").exists():
        raise RuntimeError("Produce the independent figure first.")
    with project() as op:
        Project(op, c, out).run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("number")
    p = parser.parse_args()
    render(p.output, int(p.number) if p.number.isdigit() else p.number)
