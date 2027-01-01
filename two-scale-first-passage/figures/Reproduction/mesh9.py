"""Build the fourth panel in the same coordinate system as the Origin page.
The visible grid is the empirical interval x position lattice. Linear
subdivision is used for colour inside its faces, never for statistics.
"""

from pathlib import Path
from io import BytesIO
import json, numpy as np, sys, math
from scipy.io import loadmat
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as co
import pymupdf as fitz

basedir = Path(__file__).parent
work = Path(sys.argv[1])
mat = loadmat(basedir / "data/F08.mat", squeeze_me=True)
dif = mat["delta"]
t = mat["t"]
assert dif.shape == (522, 641) and np.all(dif[:, 0] == 0)
assert np.allclose(t, np.arange(641) / 64)
Z = -np.mean(dif, axis=0)[np.arange(64)[:, None] * 10 + np.arange(11)[None, :]]
assert np.allclose(Z[:-1, -1], Z[1:, 0])
imax, jmax = np.unravel_index(Z.argmax(), Z.shape)
tm = t[10 * imax + jmax]
print(
    "Lower, equal, total",
    int((dif < 0).sum()),
    int((dif == 0).sum()),
    dif.size,
    "positive fraction",
    float((dif < 0).mean()),
)
print("Max, location and time:", Z.max(), imax + 1, jmax / 10, tm, "min", Z.min())
np.savetxt(
    work / "surface.csv",
    np.column_stack((np.arange(1, 65), Z)),
    fmt="%.12g",
    delimiter=",",
    comments="",
    header="LF interval," + ",".join("fraction %.1f" % (k / 10) for k in range(11)),
)
fm.registerFont(TTFont("E", r"C:\Windows\Fonts\euclid.ttf"))
from embed import fix

doc = fitz.open(work / "abc.pdf")
fix(doc)
w, h = doc[0].rect.width, doc[0].rect.height
buf = BytesIO()
C = canvas.Canvas(buf, pagesize=(w, h), initialFontName="E")
C.scale(w / 1000, w / 1000)
H = h * 1000 / w
C.setLineJoin(1)
C.setLineCap(1)


def path(V, color="#000000", lw=0.8, fill=None, closed=False):
    c = C.beginPath()
    for i, (x, y) in enumerate(V):
        (c.lineTo if i else c.moveTo)(x, H - y)
    if closed:
        c.close()
    if fill:
        C.setFillColor(co(fill))
    if color:
        C.setStrokeColor(co(color))
    C.setLineWidth(lw)
    C.drawPath(c, stroke=int(bool(color)), fill=int(bool(fill)))


def lab(x, y, s, fs=13.8, ang=0, align=0.5):
    C.saveState()
    C.translate(x, H - y)
    C.rotate(ang)
    C.setFillColor(co("#000000"))
    C.setFont("E", fs)
    C.drawString(-align * fm.stringWidth(s, "E", fs), -fs * 0.31, s)
    C.restoreState()


def at(a, b, z):
    return np.array([556 + 264 * a + 108 * b, 598 + 50 * a - 77 * b - 144 * z])


def P(i, j, z):
    return at(i / 63.0, j / 10.0, float(z))


pal = np.asarray(json.loads((basedir / "color_scales.json").read_text())["Rainbow.pal"]["rgb"])


def fill(z):
    return "#%02x%02x%02x" % tuple(pal[int(np.clip(round((z + 0.1) * 255), 0, 255))])


lab(723, 382, "(d)  Error reduction within LF intervals", 16.6)
lo = -0.10
hi = 0.87
# Plot walls and ticks
soft = "#c3c8cb"
for k in (0, 0.2, 0.4, 0.6, 0.8):
    path([at(0, 0, k), at(0, 1, k), at(1, 1, k)], soft, 0.58)
    a = at(0, 0, k)
    path([a - [4, 0], a], lw=0.83)
    lab(a[0] - 7, a[1], ("%g" % k), 13.65, 0, 1)
for k in (1, 16, 32, 48, 64):
    f = (k - 1) / 63
    path([at(f, 0, lo), at(f, 1, lo), at(f, 1, hi)], soft, 0.58)
    a = at(f, 0, lo)
    path([a, a + [-3, 3]], lw=0.8)
    lab(a[0] - 7, a[1] + 11, str(k))
for k in (0, 0.5, 1):
    path([at(1, k, lo), at(0, k, lo), at(0, k, hi)], soft, 0.6)
    a = at(1, k, lo)
    path([a, a + [4, 1]], lw=0.9)
    lab(a[0] + 9, a[1] + 4, "%g" % k, 13.8, 0, 0)
path(
    [at(0, 0, hi), at(0, 1, hi), at(1, 1, hi), at(1, 1, lo), at(0, 1, lo), at(0, 0, lo)],
    "#92979b",
    0.8,
)
path([at(0, 1, lo), at(0, 1, hi)], "#92979b", 0.8)
ang = -math.degrees(math.atan2(50, 264))
an2 = math.degrees(math.atan2(77, 108))
lab(688, 670, "LF interval", 15.7, ang)
lab(909, 651, "Position in interval", 14.65, an2)
lab(504, 546, "Mean error reduction", 15.5, 90)
# Hidden-face removal for an axonometric view from y < 0, x > 0.
for j in range(9, -1, -1):
    for i in range(63):
        z00, z01 = Z[i, j : j + 2]
        z10, z11 = Z[i + 1, j : j + 2]
        V = [P(i, j, z00), P(i + 1, j, z10), P(i + 1, j + 1, z11), P(i, j + 1, z01)]

        def points(t):
            return V[0] + (V[3] - V[0]) * t, V[1] + (V[2] - V[1]) * t

        def z(t):
            return ((z00 + z10) * (1 - t) + (z01 + z11) * t) * 0.5

        n = 6
        for l in range(n - 1, -1, -1):
            a, b = points(l / n)
            d, c = points((l + 1) / n)
            col = fill(z((l + 0.5) / n))
            path([a, b, c, d], col, 0.38, col, True)
        path(V[:2], "#121212", 0.55)
        if i % 3 == 0:
            path([V[0], V[3]], "#111111", 0.46)
        if j == 9:
            path([V[2], V[3]], "#111111", 0.7)
        if i == 62:
            path(V[1:3], "#111111", 0.72)
path([at(0, 0, hi), at(0, 0, lo), at(1, 0, lo), at(1, 1, lo)], lw=1)
A = P(imax, jmax, Z.max())
path([A, A + [34, -31], A + [46, -31]], lw=1)
C.setFillColor(co("#000000"))
C.setStrokeColor(co("#ffffff"))
C.setLineWidth(1)
C.circle(A[0], H - A[1], 3.15, stroke=1, fill=1)
lab(A[0] + 51, A[1] - 31, "%.3f" % Z.max(), 14.4, 0, 0)
C.showPage()
C.save()
sub = fitz.open(stream=buf.getvalue(), filetype="pdf")
doc[0].show_pdf_page(doc[0].rect, sub, 0)
doc.save(work / "Fig09.pdf", garbage=4, deflate=True)
doc[0].get_pixmap(matrix=fitz.Matrix(1.15, 1.15)).save(work / "review.png")
