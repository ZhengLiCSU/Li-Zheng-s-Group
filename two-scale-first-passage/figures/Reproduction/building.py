"""Response and first passage of the 45-story frame."""

from chart import *


def draw(c):
    return {14: response, 16: peaks, 17: probability}[c.id](c, c.d)


def response(c, d):
    t = d.t
    loc = d.first.astype(int) - 1
    first = t[loc]
    assert len(t) == 401 and d.drift.shape == (401, 45)
    p = c.add(
        [65, 47, 339, 225],
        "(a)  Interstory drift field",
        "Time (s)",
        "Story",
        (0, 20),
        (1, 45),
        5,
        [1, 15, 30, 45],
        ygap=41,
    )
    p.fieldmap(
        t,
        np.arange(1, 46),
        d.drift.T,
        "error",
        [-0.23, -0.115, 0, 0.115, 0.23],
        "Signed drift ratio (%)",
        "contour",
        dec=3,
        title_offset=88,
    )
    p.aux([8.2, first[0]], [17, d.story], K, 0)
    assert int(np.argmax(abs(d.drift[loc[0]]))) + 1 == int(d.story)
    p.dots([first[0]], [d.story], "First crossing outline", W, 2, 1.42, role="rim")
    p.dots([first[0]], [d.story], "First crossing", K, 2)
    p.text(8, 18, f"Story {int(d.story)}", 13.8, K, "right")
    for j in range(2):
        X, Y, L = ([575, 129, 403], [65, 463, 403])[j]
        ttl = [
            "(b)  Maximum absolute interstory drift ratio",
            "(c)  Absolute roof displacement",
        ][j]
        unit = ["Drift ratio (%)", "Displacement (mm)"][j]
        scale = [0.2, 100.0][j]
        lim = [(12.842, 13.208), (14.284, 14.819)][j]
        yl = [(0.19165, 0.2037), (94.7, 103.2)][j]
        vs = np.stack([d.high[j], d.lf[j], d.nn[j]]) * scale
        assert np.where(vs[0] >= scale)[0][0] == loc[j]
        strip = c.add(
            [X, Y - 50, L, 34],
            ttl,
            "",
            "",
            (0, 20),
            (0, 1.25 * vs[0].max()),
            [],
            [],
            tgap=61,
            ts=16.5,
        )
        strip.zone(lim, 0, 1.25 * vs[0].max(), H)
        for k in [0, 1, 2]:
            strip.curve(t, vs[k], HF[k], COL[k], 0, [0, 1, 3][k])
        strip.text(0.36, vs[0].max() * 0.9, "0–20 s", 11.7)
        xt = np.arange(12.85, 13.21, 0.05) if not j else np.arange(14.3, 14.81, 0.1)
        axisargs = (
            {
                "xlabs": [f"{a:.2f}" for a in xt],
                "ylabs": [f"{a:.3f}" for a in np.arange(0.192, 0.203, 0.002)],
            }
            if not j
            else {}
        )
        p = c.add(
            [X, Y, L, 141 if not j else 143],
            "",
            "Time (s)",
            unit,
            lim,
            yl,
            xt,
            [0.002, 2][j],
            fs=13.5,
            ygap=61 if not j else 46,
            **axisargs,
        )
        p.hline(scale, K, 1)
        items = {}
        for k in [0, 1, 2]:
            info = HF[k] + " " + (f"{vs[k].max():.4f}%" if not j else f"{vs[k].max():.2f} mm")
            items[k] = p.curve(
                t,
                vs[k],
                info,
                COL[k],
                SYM[k],
                0,
                [
                    int(x)
                    for x in np.flatnonzero((t >= lim[0]) & (t <= lim[1]))
                    if x % 3 == (loc[j] + k) % 3
                ],
            )
        p.key([items[k] for k in range(3)], (X + L / 2, Y - 70), 3, 12.9, gap=1.2)
        a, b = [(12.853, 0.2022), (14.305, 102.4)][j]
        tp = vs[0, loc[j]]
        p.aux([a + 0.14 * np.ptp(lim), first[j]], [b - 0.025 * np.ptp(yl), tp], K, 0)
        p.text(a, b, f"{first[j]:.2f} s", 13.2, K)
        p.text(
            lim[1] - 0.015 * np.ptp(lim),
            scale + 0.016 * np.ptp(yl),
            ["0.20% limit", "100 mm limit"][j],
            12.9,
            K,
            "right",
            "bottom",
        )
    p = c.add(
        [575, 388, 403, 218],
        "(d)  Floor displacements at first crossings",
        "Lateral displacement (mm)",
        "Floor",
        (-110, 28),
        (0, 53),
        25,
        [0, 15, 30, 45],
        ygap=49,
        ts=16.5,
        tgap=35,
    )
    p.vline(0, GREY, 2, y=[0, 45])
    objs = []
    for k in range(2):
        v = np.r_[0, 1000 * d.displacement[:, loc[k]]]
        objs.append(
            p.curve(
                v,
                np.arange(46),
                f"{first[k]:.2f} s",
                COL[k],
                SYM[k],
                0,
                [*range(2 + 2 * k, 43, 4), 45],
            )
        )
        p.text(v[-1] + 1, 49.2, f"{v[-1]:.2f} mm", 13.2, COL[k])
    p.key(objs, "sw", 1, 13.7)
    c.meta += [
        "Interpolation in (a) is for color only. Calculations and the first crossing use the stored time samples and story numbers. Legends above (b,c) give global peaks over the full 20 s."
    ]


def peaks(c, d):
    n = d.density.T
    assert int(n.sum()) == int(d.classes.sum()) == 40960 and d.first.shape == (3448, 2)
    p = c.add(
        [78, 42, 344, 228],
        "(a)  Joint response peaks",
        "Peak interstory drift ratio (%)",
        "Peak roof displacement (mm)",
        (0, 0.33),
        (0, 220),
        0.05,
        50,
        ygap=52,
    )
    u = np.where(n > 0, np.log10(np.maximum(1, n)), np.nan)
    p.fieldmap(
        d.trim[:-1] + 0.001,
        d.roof[:-1] + 1,
        u,
        "density",
        [0, 1, 2, np.log10(n.max())],
        "Histories per bin",
        "cells",
        log=True,
        title_offset=70,
        dlog=1.0,
    )
    p.vline(0.2, K, 1)
    p.hline(100, K, 1)
    for lab, pt, cnt in zip(
        ["Neither", "Drift only", "Roof only", "Both"],
        [(0.138, 24), (0.231, 24), (0.015, 156), (0.267, 183)],
        d.classes,
    ):
        p.text(*pt, lab + "\n" + str(int(cnt)), 13.3)
    x = d.first[:, 1]
    y = d.first[:, 0]
    roof = x < y
    drift = y < x
    tie = x == y
    assert tie.sum() == 1 and np.isclose(x[tie][0], 18.15)
    p = c.add(
        [576, 42, 396, 228],
        "(b)  Histories crossing both limits",
        "Roof first-passage time (s)",
        "Drift first-passage time (s)",
        (3.49, 20.32),
        (3.49, 20.32),
        4,
        4,
        ygap=43,
    )
    p.aux([3.5, 20.2], [3.5, 20.2], K, 1)
    for mask, color, name in [(roof, B, "Roof first"), (drift, R, "Drift first")]:
        p.dots(x[mask], y[mask], name, color, 2, 0.22)
    p.dots(x[tie], y[tie], "Simultaneous crossing outline", W, 5, 1.27, role="rim")
    unique = p.dots(x[tie], y[tie], f"Tie at {x[tie][0]:.2f} s", K, 5, 1.0)
    p.text(4.24, 16.4, "Roof first\n" + str(roof.sum()), 14, B)
    p.text(14.8, 6.5, "Drift first\n" + str(drift.sum()), 14, R)
    p.key([unique], p.point(10.7, 5.42), 1, 13.6)
    p = c.add(
        [78, 373, 344, 228],
        "(c)  First limit reached",
        "First-passage time (s)",
        "Histories per 0.25 s",
        (3.5, 20.05),
        (0, 2350),
        4,
        500,
        ygap=58,
    )
    items = []
    for i, label in enumerate(["Roof first", "Drift first"]):
        xx, yy = stairs(
            np.r_[d.time - 0.125, d.time[-1] + 0.125], np.r_[d.counts[i], d.counts[i, -1]]
        )
        items.append(p.curve(xx, yy, label, [B, R][i], 0, 0))
    p.key(items, "nw", 1, 14.0)
    p = c.add(
        [576, 373, 396, 228],
        "(d)  Time between first crossings",
        "Time interval (s)",
        "Cumulative fraction (%)",
        (0, 13),
        (0, 105),
        2,
        25,
        ygap=47,
    )
    items = []
    p.vline(2, GREY, 2)
    for i, label in enumerate(["Roof first", "Drift first"]):
        xx, yy = stairs(d.t, d.gap[i])
        items.append(p.curve(xx, yy, label, [B, R][i], 0, 0))
        v = d.gap[i, 40]
        assert d.t[40] == 2
        p.dots([2], [v], label + " at 2 s", [B, R][i], 2, 0.79, open=True)
        p.aux([2.1, 3.30 + i * 1.6], [v - 1, [37, 78][i]], K, 0)
        p.text(3.45 + 1.6 * i, [37, 74][i], f"{v:.1f}%", 14, [B, R][i])
    p.key(items, "se", 1, 14)
    c.meta += [
        "40960 unweighted HF histories. Empty cells are blank. Strictly ordered pairs and ties are separated. The time axes include the earliest stored time for the 3448 pairs."
    ]


def probability(c, d):
    h = 228
    w = 382
    xs = [84, 577]
    ys = [42, 373]
    labels = ["50 m/s", "45 m/s", "40 m/s"]
    a = c.add(
        [xs[0], ys[0], w, h],
        "(a)  First-passage probability",
        "Time (s)",
        "Probability",
        (0, 20.4),
        (1e-11, 0.012),
        5,
        10.0 ** np.arange(-11, -2, 2),
        ylog=True,
        ylabs=[f"10^{{{j}}}" for j in range(-11, -2, 2)],
        ygap=60,
    )
    b = c.add(
        [xs[1], ys[0], w, h],
        "(b)  Concentration of probability",
        "Number of largest contributions",
        "Cumulative share (%)",
        (0.9, 40000),
        (-2.75, 104),
        10.0 ** np.arange(5),
        25,
        xlog=True,
        xlabs=["1", "10", "100", "1000", "10000"],
        ygap=50,
    )
    p = c.add(
        [xs[0], ys[1], w, h],
        "(c)  First limit reached",
        "Share of first-passage probability (%)",
        "Median wind speed (m/s)",
        (0, 100),
        (0.46, 4.08),
        25,
        [1, 2, 3],
        ylabs=["40", "45", "50"],
        ygap=49,
    )
    g = c.add(
        [xs[1], ys[1], w, h],
        "(d)  Cumulative direct IS estimates",
        "Cumulative HF sample size (thousands)",
        "Estimate / final estimate",
        (0, 42),
        (0.91, 1.017),
        10,
        0.02,
        ygap=55,
    )
    g.zone([0, 42], 0.99, 1.01, H)
    g.hline(1, K, 2)
    g.aux([25.2, 29.7], [0.991, 0.974], K, 0)
    g.text(30.2, 0.973, "±1%", 14.0)
    items = []
    end = []
    b.text(1.45, 93, "Histories for a 50% share", 14.5)
    for i in range(3):
        u = d.series[i]
        ix = np.where(u > 0)[0]
        assert u[ix[-1]] > 0 and np.all(np.diff(ix) == 1)
        xx, yy = stairs(d.t[ix], u[ix])
        items.append(a.curve(xx, yy, labels[i], COL[i], SYM[i], 0, list(range(20, 651, 110))))
        v = d.shares[i]
        b.curve(
            np.arange(1, len(v) + 1),
            v,
            labels[i],
            COL[i],
            SYM[i],
            0,
            np.geomspace(22, len(v) - 260, 16).astype(int)[i::3] - 1,
        )
        k0 = np.where(v >= 50)[0][0] + 1
        b.text(1.45, 79.3 - 10.7 * i, labels[i], 14, COL[i])
        b.text(30, 79.3 - 10.7 * i, str(k0), 14, COL[i])
        end.append(
            g.curve(
                d.sizes / 1000,
                d.steps[:, i] / d.steps[-1, i],
                labels[i],
                COL[i],
                SYM[i],
                0,
                range(i * 2, len(d.steps), 7),
            )
        )
        left, right = d.parts[:2, i]
        y = 3 - i
        p.zone([0, left], y - 0.24, y + 0.24, B, "Roof first")
        p.zone([left, left + right], y - 0.24, y + 0.24, R, "Drift first")
        p.text(3, y, f"{left:.1f}%", 14, W)
        p.text(left + right / 2, y, f"{right:.1f}%", 12.6, W, "center")
    p.text(7.5, 3.76, "Roof first", 14, B)
    p.text(55, 3.76, "Drift first", 14, R)
    p.dots([3.5], [3.76], "Roof first", B, 1)
    p.dots([51], [3.76], "Drift first", R, 1)
    b.aux([160, 5229], [50, 50], GREY, 2)
    a.key(items, "nw", 1, 14)
    g.key(end, "se", 1, 13.75)
    c.meta += [
        "Positive cumulative probabilities on a log axis. Zero estimates before the first contribution remain in the raw data. The two ordered contributions are not renormalized to absorb the small tie share."
    ]
