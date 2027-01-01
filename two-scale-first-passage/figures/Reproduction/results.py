"""Results from paired samples. Replicates are kept together across the two methods."""

from chart import *

N = np.array([1.0, 2.0, 3.0])
MODELS = ["Single scale", "Two scales"]
BUDGETS = ["32 HF", "64 HF"]
X = "Candidate sample size"
AG = (1.0e5, 1.0, 1.0)


def panel(c, j, title, y, ylim, yt, x=X, xlabs=NT, gap=44, **kwargs):
    row, i = divmod(j, 3)
    return c.add(
        [61 + 331 * i, 37 + 297 * row, 248, 218 if c.h < 400 else 211],
        "(" + chr(97 + j) + ")  " + title,
        x,
        y,
        (0.63, 3.37),
        ylim,
        [1, 2, 3],
        yt,
        xlabs=xlabs,
        ygap=gap,
        **kwargs,
    )


def whisker(p, values, low, high, h, dy=0.079):
    xx = N + (2 * h - 1) * dy
    co = [R, B][h]
    xs = []
    ys = []
    for a, l, u in zip(xx, low, high):
        xs.extend([a - 0.046, a + 0.046, a, a, a - 0.046, a + 0.046, np.nan])
        ys.extend([l, l, l, u, u, u, np.nan])
    p.aux(xs[:-1], ys[:-1], co, 0)
    return p.dots(xx, values, BUDGETS[h], co, 2 + h, 0.82)


def paired(c, d):
    k = [6, 11, 18].index(c.id)
    names = [
        ["Limit " + q for q in ("6.613", "9.404", "12.242")],
        ["Limit " + q for q in ("3.224", "4.274", "5.067")],
        ["50 m/s", "45 m/s", "40 m/s"],
    ][k]
    low, up, step = [(0, 6.2, 1), (0.65, 2.0, 0.2), (0.08, 0.166, 0.02)][k]
    for j in range(3):
        p = panel(
            c, j, names[j], "RRMSE (10^{-5}%)" if not k else "RRMSE (%)", (low, up), step
        )
        lines = []
        for a, data in enumerate([d.single_pct, d.two_pct]):
            rms = (data[:, :, j] ** 2).mean(axis=0) ** 0.5 * AG[k]
            lines.append(p.curve(N, rms, MODELS[a], [K, R][a], a + 1, a))
        if j == 0:
            p.key(lines, "n", 2, 12.6)
    low, up, step = [(12, 99, 20), (1, 21, 4), (7, 46, 10)][k]
    for j in range(3):
        p = panel(c, j + 3, names[j], "RRMSE reduction (%)", (low, up), step)
        a = [
            whisker(p, d.gain_pct[h, :, j], d.lower_fwer[h, :, j], d.upper_fwer[h, :, j], h)
            for h in range(2)
        ]
        if j == 0:
            p.key(a, "n", 2, 12.8)


def grid(c, d):
    for j, (title, yl, lim, step) in enumerate(
        [
            ("Time of the peak", "Time (s)", (3.921, 4.105), 0.04),
            ("Position within a time step", "Offset / time step", (-0.63, 0.63), 0.25),
            ("Loss at recorded times", "Relative loss (10^{-6})", (-0.15, 3.65), 1),
        ]
    ):
        p = c.add(
            [61 + j * 331, 37, 248, 218],
            "(" + chr(97 + j) + ")  " + title,
            "Input " + Z1,
            yl,
            (-0.62, 0.735),
            lim,
            0.3,
            step,
            ygap=45,
        )
        if j == 0:
            a = p.curve(d.x, d.peak, "Continuous", K)
            b = p.curve(d.x, d.recorded, "Recorded", R)
            p.key([a, b], "nw", 1, 12.6)
        elif j == 1:
            p.hline(0, K, 2)
            xx = d.x.copy()
            y = d.phase.copy()
            br = np.nonzero(abs(np.diff(y)) > 0.5)[0] + 1
            p.curve(np.insert(xx, br, np.nan), np.insert(y, br, np.nan), col=B)
        else:
            p.curve(d.x, d.loss, col=K)
            i = np.where(np.diff(d.recorded) != 0)[0]
            i = np.where(d.loss[i] > d.loss[i + 1], i, i + 1)
            p.dots(d.x[i], d.loss[i], "Switch in recording time", R, 2, 0.71)
            p.key([p.lines[-1]], "n", 1, 12.5)


def stages(c, d, j, yl, lim, yt, names):
    p = panel(
        c,
        j,
        "Error by sampling stage",
        yl,
        lim,
        yt,
        x="Sampling stage",
        xlabs=names,
        gap=43,
        fs=13,
    )
    ll = []
    for i in range(2):
        val = d.stage[i] * (1e5 if c.id == 7 else 1.0)
        ll.append(p.curve(N + (2 * i - 1) * 0.064, val, MODELS[i], [K, R][i], i + 1, i))
    p.key(ll, "n", 2, 12.5)


def pe(c, d):
    stages(c, d, 0, "Relative error (10^{-5}%)", (0, 3.65), 1, ["Input", "Peak", "HF"])
    p = c.add(
        [392, 37, 248, 218],
        "(b)  Distribution of group errors",
        "Group RRMSE (10^{-5}%)",
        "Fraction above RRMSE level",
        (0, 15.5),
        (5e-5, 1.4),
        3,
        [0.001, 0.01, 0.1, 1],
        ylog=True,
        ygap=48,
    )
    ll = []
    for i in range(2):
        v = np.sort(d.err[i]) * 1.0e5
        y = np.arange(len(v), 0, -1) / len(v)
        ll.append(
            p.curve(
                v,
                y,
                MODELS[i],
                [K, R][i],
                i + 1,
                i,
                mark=np.unique(
                    (len(v) * (1 - 10 ** (-np.arange(0.05, 4.2, 0.28)))).astype(int)
                ),
            )
        )
    p.key(ll, "ne", 1, 12.7)
    p = panel(
        c,
        2,
        "Effect of the limit",
        "RRMSE reduction (%)",
        (0, 104),
        20,
        x="Reference probability",
        xlabs=PROB,
    )
    a = [p.curve(N, row, BUDGETS[h], [R, B][h], h + 2, h) for h, row in enumerate(d.gain)]
    p.key(a, "n", 2, 12.8)


def duff(c, d):
    p = panel(c, 0, "Directions sampled", "Number of directions", (0, 12500), 3000, gap=47)
    ll = [
        p.curve(N, arr, label, COL[k], SYM[k], DASH[k])
        for k, (arr, label) in enumerate(
            [
                (d.n_single, "Single scale"),
                (d.n_two, "Coarse profile"),
                (d.n_refine, "Refined profile"),
            ]
        )
    ]
    p.key(ll, "nw", 1, 12.6)
    stages(c, d, 1, "Relative error (%)", (0, 1.23), 0.25, ["Direction", "Amplitude", "HF"])
    p = panel(c, 2, "Amplitude integration", "RRMSE (%)", (0.8, 2.55), 0.4)
    ll = [
        p.curve(N + [-0.06, 0.06, 0, 0][j], v, l, COL[j], SYM[j], j)
        for j, (v, l) in enumerate(
            [
                (d.result[0], "Single scale"),
                (d.result[1], "Refine all"),
                (d.result[2], "Two scales"),
                (d.no_coarse, "Omit Eq. (A.7)"),
            ]
        )
    ]
    p.key(ll, "n", 2, 11.3)


def wind(c, d):
    for j, (name, lim, yt) in enumerate(
        [
            ("Wind sampling", (0.084, 0.156), 0.015),
            ("Candidate selection", (0.007, 0.036), 0.005),
            ("HF selection", (0.003, 0.027), 0.005),
        ]
    ):
        p = panel(c, j, name, "Relative error (%)", lim, yt, gap=46)
        ll = []
        if not j:
            for i in [0, 1]:
                a = (np.mean(d.stage[0, i] ** 2, axis=0)) ** 0.5
                ll.append(p.curve(N, a, MODELS[i], [K, R][i], i + 1, i))
            p.key(ll, "n", 2, 12.5)
        else:
            for h in [0, 1]:
                if j == 1:
                    a = d.stage[j, 0, h]
                    b = d.stage[j, 1, h]
                    ll.append(
                        p.curve(N - 0.067, a, "Single, " + str([32, 64][h]), K, 1 + h, h)
                    )
                    ll.append(
                        p.curve(N + 0.067, b, "Two, " + str([32, 64][h]), [R, B][h], 1 + h, h)
                    )
                else:
                    assert np.max(np.abs(d.stage[j, 1] - d.stage[j, 0])) < 2.0e-10
                    ll.append(p.curve(N, d.stage[j, 1, h], BUDGETS[h], [R, B][h], 2 + h, h))
            p.key(ll, "n", 2, 12.4)


def comparison(c, d):
    for j, s in enumerate([50, 45, 40]):
        p = panel(c, j, str(s) + " m/s", "Mean difference (%)", (0, 0.021), 0.005, gap=47)
        ll = [
            p.curve(
                N + (2 * h - 1) * 0.074,
                d.bias_external_pct[j, h],
                BUDGETS[h],
                [R, B][h],
                h + 2,
                h,
            )
            for h in [0, 1]
        ]
        if not j:
            p.key(ll, "n", 2, 12.9)
    for j, s in enumerate([50, 45, 40]):
        p = panel(
            c, j + 3, str(s) + " m/s", "Mean difference (%)", (-0.068, 0.045), 0.02, gap=49
        )
        p.hline(0, K, 2)
        ll = [
            whisker(p, d.bias_direct_pct[j, h], d.direct_low[j, h], d.direct_high[j, h], h)
            for h in [0, 1]
        ]
        if not j:
            p.key(ll, "n", 2, 12.9)


def refinement(c, d):
    for j, (name, yl, lim, yt, v, xlabs) in enumerate(
        [
            (
                "Candidate selection",
                "Relative error (%)",
                (0, 0.026),
                0.005,
                d.candidate,
                ["Initial", "Direction", "Peak"],
            ),
            (
                "HF selection",
                "Relative error (%)",
                (0.00005, 0.05),
                1,
                d.last,
                ["Initial", "Peak", "Allocation"],
            ),
        ]
    ):
        p = panel(
            c,
            j,
            name,
            yl,
            lim,
            yt,
            x="Last refinement applied",
            xlabs=xlabs,
            fs=13,
            gap=47,
            ylog=bool(j),
        )
        p.curve(N, v, col=[B, R][j], marker=[3, 2][j])
        for i in range(3):
            p.text(
                N[i] + (-0.011 if i == 2 else 0.1),
                (v[i] - 0.0024 if i == 2 else v[i] + 0.00244)
                if not j
                else v[i] * (0.56 if i == 2 else 1.82),
                f"{v[i]:.5f}" if not j else f"{v[i]:.6f}",
                12.1,
                ha="center",
            )
    p = panel(
        c,
        2,
        "Effect on total error",
        "RRMSE (%)",
        (0.10, 0.17),
        0.02,
        x="Stages refined",
        xlabs=["Neither", "Candidate", "Both"],
        fs=13,
    )
    ll = [p.curve(N, v, MODELS[j], [K, R][j], j + 1, j) for j, v in enumerate(d.total)]
    p.key(ll, "n", 2, 12.6)
    p.text(2, 0.132, "Wind sampling unchanged", 12.7, ha="center")


def draw(c):
    return {
        5: grid,
        6: paired,
        7: pe,
        11: paired,
        12: duff,
        15: wind,
        18: paired,
        19: comparison,
        20: refinement,
    }[c.id](c, c.d)
