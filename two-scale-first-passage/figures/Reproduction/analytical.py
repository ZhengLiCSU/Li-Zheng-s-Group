"""Analytical case. Contours are evaluated from the archived gridded responses."""

from chart import *


def draw(c):
    return overview(c, c.d)


def overview(c, d):
    x = d.analytic_z1[0]
    y = d.analytic_z2[:, 0]
    v = d.analytic_true_peak
    Y = 37
    E = 359
    p = c.add(
        [56, Y, 207, 220],
        "(a)  HF peak response",
        "Input " + Z1,
        "Input " + Z2,
        (-6, 6),
        (-6, 6),
        5,
        2,
        ygap=39,
    )
    p.fieldmap(x, y, v, "magnitude", [0, 5, 10, 15, 20, 25, 30], "Peak", title_offset=64)
    cs = contours(x, y, v, d.thresholds)
    for i, xy in enumerate(cs):
        p.aux(xy[:, 0], xy[:, 1], K, 0)
        # The labels lie in the low-response interior. Only the fine leaders cross a color transition.
        xx = [-3.12, 0.45, 4.15][i]
        sel = np.nanargmin(np.where(xy[:, 1] > 0, abs(xy[:, 0] - xx), np.inf))
        ex, ey = xy[sel]
        tx = [-3.96, -0.48, 3.15][i]
        ty = [2.46, 1.93, 1.31][i]
        sx = tx + 0.28
        sy = ty + 0.38
        split = [0.74, 0.46, 0.34][i]
        mx = sx + (ex - sx) * split
        my = sy + (ey - sy) * split
        p.aux([sx, mx], [sy, my], W, 0)
        p.aux([mx, ex], [my, ey], K, 0)
        p.text(tx, ty, f"{d.thresholds[i]:.2f}", 13.3, W, "center")
    p = c.add(
        [403.5, Y, 207, 220],
        "(b)  Peak prediction error",
        "Input " + Z1,
        "Input " + Z2,
        (-6, 6),
        (-6, 6),
        5,
        2,
        ygap=39,
    )
    err = np.abs(d.analytic_neural_peak - v)
    assert err.max() < 0.25
    p.fieldmap(
        x,
        y,
        err,
        "magnitude",
        [0, 0.05, 0.10, 0.15, 0.2, 0.25],
        "Absolute error",
        dec=2,
        title_offset=74,
    )
    p = c.add(
        [751, Y, 207, 220],
        "(c)  Response time history",
        "Time (s)",
        "Signed response",
        (0, 8),
        (-0.1, 2.68),
        2,
        0.5,
        ygap=41,
    )
    ts = np.linspace(0, 8, d.analytic_path_true.shape[-1])
    items = [
        p.curve(ts, u[0], HF[j], COL[j], SYM[j], 0, range(33 + j * 33, 638, 116))
        for j, u in enumerate(
            [d.analytic_path_true, d.analytic_path_low, d.analytic_path_prediction]
        )
    ]
    p.key(items, "nw", 1, 13.1)
