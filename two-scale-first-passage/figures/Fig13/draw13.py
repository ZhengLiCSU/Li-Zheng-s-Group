"""Scaled architectural schematic and coefficient plots for the 45-story example.
Run with Python, reportlab, numpy and pymupdf. Fonts are read from the local system.
The file frame_basis.npz contains Wload.T and Wout from Building/data/lf100.npz.
"""

from pathlib import Path
from html import escape
import os, math, sys
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import pymupdf as pdf

P = Path(__file__).parent
fonts = Path(os.environ.get("EUCLID_DIR", r"C:\Windows\Fonts"))
for n, s in [("Euclid", ""), ("EuclidBold", "b"), ("EuclidItalic", "i")]:
    fm.registerFont(TTFont(n, str(fonts / ("euclid" + s + ".ttf"))))
W, H = 1180, 665
scale = 509 / W
c = Canvas(str(P / "Fig13.pdf"), pagesize=(W * scale, H * scale))
c.scale(scale, scale)
c.setTitle("45-story frame and its linearized impulse response")
c.setLineCap(1)
c.setLineJoin(1)
svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="179.56mm" height="{H * 179.56 / W:.3f}mm" viewBox="0 0 {W} {H}">',
    "<title>Nonlinear frame and linearized response approximation</title>",
]
ink = "#000000"
grey = "#444444"
navy = "#000080"


def group(n):
    svg.append('<g id="' + n + '">')


def end():
    svg.append("</g>")


def path(points, s=ink, l=1, f=None, closed=False):
    cmd = c.beginPath()
    for k, (x, y) in enumerate(points):
        if not k:
            cmd.moveTo(x, H - y)
        else:
            cmd.lineTo(x, H - y)
    if closed:
        cmd.close()
    if s:
        c.setStrokeColor(HexColor(s))
    if f:
        c.setFillColor(HexColor(f))
    c.setLineWidth(l)
    c.drawPath(cmd, stroke=int(bool(s)), fill=int(bool(f)))
    dd = " ".join(
        [("M" if not i else "L") + f"{x:.3f},{y:.3f}" for i, (x, y) in enumerate(points)]
    ) + (" Z" if closed else "")
    svg.append(
        f'<path d="{dd}" stroke="{s or "none"}" stroke-width="{l}" fill="{f or "none"}" stroke-linejoin="round" stroke-linecap="round"/>'
    )


def line(a, b, col=ink, w=1.2):
    path([a, b], col, w)


def poly(p, f, s=None, l=1):
    path(p, s, l, f, True)


def rect(x, y, w, h, f, s=None, l=1):
    poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], f, s, l)


def txt(x, y, t, size=19, col=ink, align="middle", style="Euclid", turn=0):
    c.saveState()
    c.translate(x, H - y)
    c.rotate(-turn)
    c.setFillColor(HexColor(col))
    c.setFont(style, size)
    w = fm.stringWidth(t, style, size)
    dx = {"start": 0, "end": -w, "middle": -w / 2}[align]
    c.drawString(dx, 0, t)
    c.restoreState()
    bold = "bold" if style.endswith("Bold") else "normal"
    it = "italic" if style.endswith("Italic") else "normal"
    svg.append(
        f'<text x="{x:.3f}" y="{y:.3f}" transform="rotate({turn:.3f} {x:.3f} {y:.3f})" fill="{col}" font-family="Euclid" font-weight="{bold}" font-style="{it}" font-size="{size}" text-anchor="{align}">{escape(t)}</text>'
    )


def arrow(a, b, col=ink, l=1.5, u=7, dbl=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    v = (b - a) / np.linalg.norm(b - a)
    r = np.array([-v[1], v[0]]) * u * 0.38
    line(a + v * (u * 0.6 if dbl else 0), b - v * u * 0.5, col, l)
    poly([b, b - v * u + r, b - v * u - r], col)
    if dbl:
        poly([a, a + u * v + r, a + u * v - r], col)


def tint(a, b, t):
    return "#" + "".join(
        f"{int(round((1 - t) * int(a[j : j + 2], 16) + t * int(b[j : j + 2], 16))):02x}"
        for j in [1, 3, 5]
    )


def frame(x0, x1, braced):
    y0 = 441
    dy = 8.44
    top = y0 - dy * 45
    xs = np.linspace(x0, x1, 4)
    for x in xs:
        line((x, y0), (x, top), ink, 1.65)
        line((x - 10, y0), (x + 10, y0), ink, 1.8)
        for k in (-7, -3, 1, 5, 9):
            line((x + k, y0 + 0.4), (x + k - 4, y0 + 6), ink, 0.84)
    for k in range(1, 46):
        y = y0 - dy * k
        line((x0, y), (x1, y), ink, 1.0 if k < 45 else 1.72)
        if braced:
            for a, b in zip(xs, xs[1:]):
                line((a, y), (b, y + dy), ink, 0.62)
                line((a, y + dy), (b, y), ink, 0.62)
        if k in (1, 15, 30, 45):
            line((x1 + 5, y), (x1 + 15, y), ink, 0.86)
            txt(x1 + 20, y + 5, str(k), 16, ink, "start")
    for x in xs:
        line((x, y0 + 11), (x, y0 + 24), ink, 0.88)
        line((x - 3.5, y0 + 21), (x + 3.5, y0 + 14), ink, 1.05)
    line((x0 - 5, y0 + 17.5), (x1 + 5, y0 + 17.5), ink, 0.96)
    txt((x0 + x1) / 2, 480, "3 × 8 m", 17)
    if braced:
        xd = x0 - 23
        for yy in [top, y0]:
            line((xd - 5, yy), (x0 - 4, yy), ink, 0.95)
        arrow((xd, top), (xd, y0), ink, 1.0, 7, True)
        txt(xd - 9, (y0 + top) / 2, "45 × 3.6 m = 162 m", 18, turn=-90)
    else:
        for k in (1, 5, 10, 15, 20, 25, 30, 35, 40, 45):
            yy = y0 - dy * k
            arrow((x0 - 43, yy), (x0 - 2, yy), navy, 1.6, 8.5)
        txt(x0 - 27, top + 27, "Wind", 16, navy)


def joint(x, y):
    w = 8
    h = 48
    long = 76
    # Orthogonal members and joint displacements in the plane of loading.
    path([(x - w, y - h), (x - w, y - w), (x - long, y - w)], ink, 1.7)
    path([(x + w, y - h), (x + w, y - w), (x + long, y - w)], ink, 1.7)
    path([(x - w, y + h), (x - w, y + w), (x - long, y + w)], ink, 1.7)
    path([(x + w, y + h), (x + w, y + w), (x + long, y + w)], ink, 1.7)
    for xx, yy, rx, ry in [
        (x, y - h, w, 0),
        (x, y + h, w, 0),
        (x - long, y, 0, w),
        (x + long, y, 0, w),
    ]:
        line((xx - rx, yy - ry), (xx + rx, yy + ry), ink, 1.0)
    rect(x - 4, y - 4, 8, 8, navy)
    arrow((x, y), (x + 88, y), navy, 2, 9)
    arrow((x, y), (x, y - 61), navy, 2, 9)
    txt(x + 99, y + 4, "u", 20, navy, style="EuclidItalic")
    txt(x + 108, y + 9, "y", 14, navy, style="EuclidItalic")
    txt(x + 16, y - 51, "u", 20, navy, style="EuclidItalic")
    txt(x + 25, y - 46, "z", 14, navy, style="EuclidItalic")
    arc = [(x + 31 * math.cos(f), y + 31 * math.sin(f)) for f in np.linspace(-1.92, -3.79, 36)]
    path(arc, navy, 1.9)
    arrow(arc[-6], arc[-1], navy, 1.8, 7.8)

    def ellipse(t):
        return (x - 48 + 5 * math.cos(t) + 1.8 * math.sin(t), y - 28 - 7.8 * math.sin(t))

    path([ellipse(t) for t in np.linspace(0, 2 * math.pi, 80)], navy, 1.75)
    line((x - 51.5, y - 28), (x - 44.5, y - 28), navy, 1.4)
    txt(x - 37, y - 20, "x", 15, navy, style="EuclidItalic")


group("frame")
txt(294, 25, "(a) Nonlinear frame (HF)", 24)
txt(888, 25, "(b) Linearized response (LF)", 24)
line((587, 7), (587, 513), "#666666", 0.9)
frame(97, 238, True)
txt(165, 507, "Braced elevation (x–z)", 18)
end()
group("plan")
txt(435, 61, "Typical floor plan", 19)
x0 = 358
y0 = 82
p = 49
for j in range(4):
    x = x0 + p * j
    y = y0 + p * j
    line((x, y0), (x, y0 + 3 * p), ink, 1.9)
    line((x0, y), (x0 + 3 * p, y), ink, 1.35)
    for k in range(4):
        rect(x - 3.1, y0 + p * k - 3.1, 6.2, 6.2, ink)
for j in range(4):
    x = x0 + p * j
    y = y0 + p * j
    for xx, yy in [(x, 248), (524, y)]:
        line((xx - 3.5, yy + 3.5), (xx + 3.5, yy - 3.5), ink, 1.15)
    line((x, 237), (x, 253), ink, 0.8)
    line((513, y), (530, y), ink, 0.8)
line((353, 248), (510, 248), ink, 0.92)
line((524, 76), (524, 235), ink, 0.92)
txt(432, 269, "3 × 8 m", 17)
txt(545, 156, "3 × 8 m", 17, turn=-90)
arrow((325, 228), (325, 174), navy, 1.75, 8)
txt(325, 162, "y", 19, navy, style="EuclidItalic")
arrow((325, 228), (349, 228), ink, 1.28, 6)
txt(339, 218, "x", 18, ink, style="EuclidItalic")
txt(435, 303, "Four parallel frames", 19)
txt(435, 327, "Common in-plane motion", 18)
end()
group("joint")
joint(426, 418)
txt(435, 507, "Joint coordinates", 18)
end()
group("linear")
frame(653, 794, False)
txt(724, 507, "In-plane elevation (y–z)", 18)
txt(1009, 62, "Spatial basis vectors", 20)
txt(943, 101, "Load", 18, ink)
txt(1082, 101, "Response", 18, ink)

a = np.load(P / "frame_basis.npz")
# Normalize the magnitude of each displayed column separately.
for s, (mat, x0, col) in enumerate(
    [(a["load"], 892, "#000000"), (a["response"], 1013, "#000000")]
):
    v = np.abs(mat) / np.abs(mat).max(0)
    assert v.shape == (45, 6 + 2 * s)
    rw = 17
    rh = 6.0
    for i in range(45):
        for j in range(v.shape[1]):
            rect(
                x0 + rw * j,
                111 + (44 - i) * rh,
                rw,
                rh,
                tint("#ffffff", col, v[i, j]),
                "#ffffff",
                0.47,
            )
    rect(x0, 111, rw * v.shape[1], 270, None, grey, 0.85)
    for j in range(v.shape[1]):
        txt(x0 + 8.5 + j * rw, 400, str(j + 1), 14)
    for k in [1, 15, 30, 45]:
        y = 111 + (45 - k + 0.5) * rh
        line((x0 - 5, y), (x0, y), ink, 0.8)
        if not s:
            txt(x0 - 10, y + 5, str(k), 16, ink, "end")
    x = x0 + rw * v.shape[1] / 2
    for k in range(42):
        rect(x - 45 + k * 2.15, 423, 2.24, 9, tint("#ffffff", col, k / 41))
    rect(x - 45, 423, 90, 9, None, grey, 0.6)
    txt(x - 45, 450, "0", 15)
    txt(x + 45, 450, "1", 15)
txt(854, 246, "Story", 18, turn=-90)
txt(1020, 479, "Relative magnitude", 18)
txt(1020, 504, "within each vector", 18)
end()
group("comparison")

# One row per mechanical feature. The vectors span input and output spaces.
# They do not count the mechanical degrees of freedom.
rows = [
    ("Model feature", "HF model", "LF model"),
    (
        "Spatial representation",
        "540 in-plane degrees of freedom",
        "6 load vectors and 8 response vectors",
    ),
    ("Restoring force", "Geometrically nonlinear", "Linearized at gravity equilibrium"),
    (
        "Response calculation",
        "Newmark integration, 0.05 s step",
        "Impulse response convolution, 0.10 s grid",
    ),
    (
        "Displacements at 45 floors",
        "Computed directly every 0.05 s",
        "Interpolated to the 0.05 s grid",
    ),
]
line((7, 523), (1172, 523), ink, 2.05)
line((7, 551), (1172, 551), ink, 1.05)
for i, row in enumerate(rows):
    y = 543 if i == 0 else 572 + (i - 1) * 25.5
    st = "EuclidBold" if i == 0 else "Euclid"
    size = 19 if not i else 18.5
    for col, (x, align, max_width) in enumerate(
        [(13, "start", 258), (487, "middle", 397), (939, "middle", 453)]
    ):
        label = row[col]
        assert fm.stringWidth(label, st, size) < max_width
        txt(x, y, label, size, ink, align, st)
line((7, 659), (1172, 659), ink, 1.75)
end()
c.showPage()
c.save()
(P / "Fig13.svg").write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")
d = pdf.open(P / "Fig13.pdf")
d[0].get_pixmap(dpi=600).save(P / "Fig13.png")
d[0].get_pixmap(matrix=pdf.Matrix(2.45, 2.45)).save(P / "preview.png")
