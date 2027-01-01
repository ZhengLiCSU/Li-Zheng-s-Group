"""Duffing histories and peaks for Figs. 8 to 10."""

from chart import *


def draw(c):
    return {8: histories, 9: phase, 10: excursion}[c.id](c, c.d)


def histories(c, d):
    t = d.t
    w = 253
    h = 211
    xs = [74, 402, 730]
    ys = [36, 347, 658]
    c.meta += [
        "The first six axes use the same three time series as the source figure. Two insets display the original 2048 test pairs around the second threshold. The empirical distributions use the 522 histories evaluated by the network."
    ]
    for r in (0, 1):
        for j in range(3):
            name = ["Displacement", "Velocity"][r]
            ttl = f"({chr(97 + r * 3 + j)})  {name}, case {j + 1}"
            lim = [4.24, 6.3][r]
            p = c.add(
                [xs[j], ys[r], w, h],
                ttl,
                "Time (s)",
                (["Displacement / (0.055 m)", "Velocity / (0.38 m/s)"][r] if not j else ""),
                (0, 10),
                (-lim, lim),
                2.5,
                2,
                ygap=47,
            )
            obj = []
            for i, y in enumerate([d.traceHF, d.traceLF, d.traceNN]):
                obj.append(
                    p.curve(
                        t,
                        y[j, r],
                        HF[i],
                        COL[i],
                        SYM[i],
                        [0, 0, 1][i],
                        range(39 + i * 36, 636, 165),
                    )
                )
            if not r and not j:
                p.key(obj, "n", 3, 12.75, gap=1)
            if r == 1 and j == 2:
                q = p.zoom(
                    [xs[j] + 28, ys[r] + 139, 68, 46],
                    (4.795, 5.005),
                    (-5.55, -1.9),
                    [4.85, 4.95],
                    [-5, -3],
                    obj,
                    link=[((4.795, -4.7), (3.82, -3.95))],
                    fs=10.5,
                )
                q.hline(-float(d.thresholds[2]), K, 2)
    z = d.thresholds[1]
    for j, (pred, ids, tit, cl) in enumerate(
        [
            (d.nn, d.mask, "(g)  Peak before grid check", R),
            (d.grid, d.check, "(h)  Peak after grid check", B),
        ]
    ):
        mask = ids.astype(bool)
        p = c.add(
            [xs[j], ys[2], w, h],
            tit,
            "HF peak",
            "Predicted peak",
            (0, 7.5),
            (0, 7.5),
            2,
            2,
            ygap=45,
        )
        obj = [
            p.dots(d.peak[~mask], pred[~mask], "Other cases", K, 2, 0.32),
            p.dots(d.peak[mask], pred[mask], "Marked cases", cl, 2, 0.38),
        ]
        obj.append(p.aux([0, 7.5], [0, 7.5], K, 2))
        p.text(0.045, 0.905, f"Limit = {z:.3f}", 13.7, unit="axes")
        p.text(0.045, 0.803, ["LF + NN (522)", "Grid check (1778)"][j], 12.8, cl, unit="axes")
        p.text(0.045, 0.705, "Other inputs", 12.8, K, unit="axes")
        lim = (z - 0.26, z + 0.26)
        u = p.zoom(
            [xs[j] + 142, ys[2] + 110, 99, 66],
            lim,
            lim,
            [4.1, 4.4],
            [],
            obj,
            link=[((lim[1], lim[0]), (7.12, 3.59))],
            fs=11,
            zoom_sf=0.43,
        )
        u.vline(z, K, 2)
        u.hline(z, K, 2)
    p = c.add(
        [xs[2], ys[2], w, h],
        "(i)  Time-history error",
        "Relative RMSE (%)",
        "Empirical CDF",
        (5, 105),
        (0, 1.04),
        [5, 10, 20, 50, 100],
        0.25,
        xlog=True,
        ygap=51,
    )
    obj = []
    for i, v in enumerate([d.relLF, d.relNN]):
        assert len(v) == 522
        x, y = stairs(np.r_[4, np.sort(v), 110], np.r_[0, np.arange(1, 523) / 522, 1])
        obj.append(
            p.curve(x, y, HF[i + 1], COL[i + 1], SYM[i + 1], 0, [101, 271, 503, 747, 941])
        )
    p.key(obj[::-1], "nw", 1, 12.5)


def phase(c, d):
    z = float(d.thresholds[0])
    F = [75, 552]
    y = [44, 405]
    w = 342
    h = 239
    p = c.add(
        [F[0], y[0], w, h],
        "(a)  Phase paths near the limit",
        "Displacement / (0.055 m)",
        "Velocity / (0.38 m/s)",
        (-3.4, 3.4),
        (-4.5, 5.2),
        1,
        2,
        ygap=45,
    )
    obj = [
        p.curve(*v, label=HF[i], col=COL[i], style=[0, 0, 1][i])
        for i, v in enumerate([d.phaseHF, d.phaseLF, d.phaseNN])
    ]
    p.hline(z, K, 2)
    p.hline(-z, K, 2)
    p.text(3.16, z + 0.34, "Limit", 13, ha="right")
    p.key(obj, "n", 3, 13)
    p = c.add(
        [F[1], y[0], w, h],
        "(b)  HF phase-space occupancy",
        "Displacement / (0.055 m)",
        "Velocity / (0.38 m/s)",
        (-4, 4),
        (-8, 8),
        1,
        4,
        ygap=46,
    )
    p.fieldmap(
        np.linspace(-3.975, 3.975, 160),
        np.linspace(-7.95, 7.95, 160),
        d.counts,
        "density",
        range(6),
        "Time-point count",
        "cells",
        log=True,
        title_offset=92,
    )
    p.hline(z, K, 1)
    p.hline(-z, K, 1)
    p.text(-3.78, 6.9, f"Limit = {z:.3f}", 13.4)
    p = c.add(
        [F[0], y[1], w, h],
        "(c)  HF response across inputs",
        "Time (s)",
        "Instantaneous normalized response",
        (0, 10),
        (0, 8),
        2,
        2,
        ygap=47,
        ls=14.2,
    )
    obj = [
        p.curve(
            d.t,
            v,
            ["Median", "90th percentile", "99th percentile"][i],
            COL[i],
            SYM[i],
            0,
            range(92 + i * 20, 630, 89),
        )
        for i, v in enumerate(d.quantiles)
    ]
    p.hline(z, K, 2)
    p.key(obj, "nw", 1, 13.6)
    assert d.delta.shape == (522, 641) and np.all(d.delta[:, 0] == 0)
    assert np.allclose(d.t, np.arange(641) / 64)
    assert np.isclose(np.nansum(np.round(10**d.counts)), 2048 * 641)
    c.meta += ["Occupied-bin counts on a base-10 logarithmic scale. Empty bins are blank."]


def excursion(c, d):
    z = d.thresholds[0]
    i = int(d.selectedIndex) - 1
    sel = np.abs(d.sub - z) <= 0.025
    p = c.add(
        [75, 65, 252, 206],
        "(a)  Peaks near the first limit",
        "LF substep peak",
        "LF peak shortfall",
        (z - 0.027, z + 0.027),
        (-0.01, 0.26),
        [3.2, 3.22, 3.24],
        0.05,
        xlabs=["3.20", "3.22", "3.24"],
        ygap=53,
    )
    sel[i] = False  # The selected record gets its own foreground symbol.
    p.dots(d.sub[sel], d.sub[sel] - d.sparse[sel], "Peaks near limit", K, 2, 0.66)
    p.vline(z, K, 2)
    p.dots([d.sub[i]], [d.sub[i] - d.sparse[i]], "Selected", R, 5)
    p.text(d.sub[i] - 0.002, d.sub[i] - d.sparse[i] + 0.022, "Selected", 13.2, R, "right")
    for j in [0, 1]:
        v = np.maximum.accumulate if not j else np.asarray
        p = c.add(
            [402 + j * 328, 65, 252, 206],
            ["(b)  Running peaks", "(c)  Response near first passage"][j],
            "Time (s)",
            "Response / limit",
            [(-0.16, 10.16), (6.75, 7.66)][j],
            [(-0.028, 1.12), (0.19, 1.08)][j],
            [2, [6.8, 7.0, 7.2, 7.4, 7.6]][j],
            [0.25, 0.2][j],
            ygap=52,
            ts=16.2,
        )
        p.hline(1, K, 2)
        h = p.curve(d.t, v(d.HFmag) / z, "HF reporting grid", K)
        m = p.curve(d.tsub, v(d.LFmag) / z, "LF substeps", R, 0, 1)
        a = p.dots(
            d.tsub[::4], v(d.LFmag[::4]) / z, "LF reporting nodes", B, 2, 0.56, open=True
        )
        if not j:
            p.key([h, m, a], (500, 14), 3, 14)
    c.meta += [
        "Only LF output times are marked with circles. The substep and HF curves retain all time points."
    ]
