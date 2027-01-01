"""Peak interpolation and conditional integration over the reporting grid."""

from functools import lru_cache

import numpy as np
from benchmark import BOUNDS
from dual_design import WORK, priority
from dual_design import callback
from phase_dense import score
from scipy.interpolate import (
    Akima1DInterpolator,
    CubicSpline,
    PchipInterpolator,
    PPoly,
    make_interp_spline,
)
from section_model import Section, conditional, cover, fine_sd, phi
from section_model import X as contour_grid
from section_model import diff
from section_online import rr


def fit_curve(x, z, j):
    if j == 3:
        return PchipInterpolator(x, z)
    if j == 4:
        return Akima1DInterpolator(x, z, extrapolate=True)
    if j == 2:
        return CubicSpline(x, z)
    return PPoly.from_spline(make_interp_spline(x, z, k=(1, 2, 3, 3, 3, 5)[j]))


@lru_cache(None)
def calibration():
    with np.load(WORK / "controls.npz") as f:
        config = f["methods"]
        basis = f["basis"]
        xt = f["x"]
        counts = f["counts"]
        gain = f["spread"]
    M = []
    for k, sel in enumerate(config):
        c = {}
        for arm, a in enumerate(sel):
            j, b = divmod(int(a), 5)
            v = ((0, 1, 2, 3, 11) if arm == 0 else (4, 5, 6, 7, 12))[b]
            for t in [v, 8, 9, 10, 13]:
                if (j, t) not in c:
                    c[j, t] = fit_curve(xt, basis[:, k, t], j)
        M.append(c)
    return Section(57), xt, config, counts, M, gain


def predictions(k, x, a, s, b, arms):
    g, xt, methods, counts, models, gain = calibration()
    X = np.clip(x, xt[0], xt[-1])
    F = models[k]
    values = {}

    def y(t):
        key = (j, t)
        if key not in values:
            values[key] = F[key](X)
        return values[key]

    pred = []
    for arm in arms:
        u = methods[k, arm]
        j, row = divmod(int(u), 5)
        t = ((0, 1, 2, 3, 11) if arm == 0 else (4, 5, 6, 7, 12))[row]
        raw = y(t)
        if row == 1:
            raw = np.sqrt(np.maximum(raw, 0.0))
        if row == 2:
            raw = a + raw
        if row == 3:
            raw = a + raw * s
        if row == 4:
            raw = a + (BOUNDS[k] - raw) / b
        if arm == 1:
            raw = raw + y(10)
        if arm == 3:
            raw = raw + y(13) * y(9)
        if arm == 2:
            phase = y(8)
            raw = raw + (phase - np.rint(phase)) ** 2 * y(9)
        cap = np.maximum(0.05, 10 * s)
        pred.append(np.maximum(0.0, a + np.clip(raw - a, -cap, cap)))
    return np.stack(pred, axis=-1)


def probabilities(x, k, m):
    alt = np.abs(x) > 0.95 * BOUNDS[k]
    z = score(alt.astype(float), m)
    avg = z.mean(axis=1, keepdims=True)
    T = 0.9 + 0.1 * np.divide(z, avg, out=np.ones_like(z), where=avg > 0.0)
    return T


def draw_residuals(X, W, g, k, h, seed, m, arms, solver, details=False):
    r, N = X.shape
    a, s, b = g.evaluate(X, k)
    V = predictions(k, X, a, s, b, arms)
    tau = g.a[k] + (W[:, :, None] * diff(V, a[:, :, None])).mean(1)
    P = probabilities(X, k, m)
    U = np.array([rr(j, 341, N, h, k).random() for j in seed])[:, None]
    off = np.sum(np.cumsum(P, axis=1) < (N * U), axis=1, keepdims=True)
    row = np.arange(r)[:, None]
    J = (off + np.arange(m) * N) // m
    w = W[row, J]
    x = X[row, J]
    Q = P[row, off]
    approx = a[row, J]
    sc = s[row, J]
    sl = b[row, J]
    first = np.c_[x.ravel(), approx.ravel()]
    y0 = solver(first).reshape(r, m)
    width = np.maximum(0.05, 10.0 * sc)
    v = np.maximum(0.0, approx + np.clip((BOUNDS[k] - y0) / sl, -width, width))
    t = fine_sd(approx, v, sc, sl) * calibration()[-1][k]
    # At the outermost nodes of the contour interpolation table the transported
    # derivative no longer resolves extrapolation. Retain the same query count and
    # positive proposal but put a distance-dependent lower bound on its spread.
    dx = np.maximum(0.0, np.maximum(contour_grid[0] - x, x - contour_grid[-1]))
    t = np.maximum(t, np.minimum(0.4, 0.2 * dx))
    prob = priority(v, w, x, t, sc, 0.0, k, "risk")
    R = np.array([rr(j, 3145, N, h, k).random() for j in seed])
    Z = np.array(
        [
            (rg.standard_t(2), rg.random(), rg.normal())
            for rg in [rr(j, 349, N, h, k) for j in seed]
        ]
    )
    pick = (np.arange(r), (np.cumsum(prob, axis=1) < R[:, None]).sum(1))
    rho = cover(x[pick], k)
    yy = np.where(Z[:, 1] < rho, abs(Z[:, 2]), abs(v[pick] + Z[:, 0] * t[pick]))
    wy = 2 * phi(yy) / conditional(yy, v[pick], t[pick], 2, rho)
    last = np.c_[x[pick], yy]
    f = solver(last)
    residual = w[pick] * wy * ((f >= BOUNDS[k]) * 1.0 - (yy >= v[pick])) / (m * prob[pick])
    step = (w[..., None] * diff(v[..., None], V[row, J])).mean(1) / Q
    result = tau + step + residual[:, None] / Q
    info = np.c_[
        residual[:, None] / Q, Q, P.min(1), prob.min(1), 0.5 * np.mean(abs(P - 1.0), axis=1)
    ]
    assert np.all(np.diff(J, axis=1) > 0) and np.all(P >= 0.899999) and np.all(prob > 0.0)
    assert np.max(abs(P.mean(1) - 1.0)) < 1.0e-11 and np.max(abs(prob.sum(1) - 1.0)) < 1.0e-12
    audit = (
        {}
        if not details
        else dict(
            tail=tau,
            shift=step,
            final=residual[:, None] / Q,
            amplitude_ratio=wy,
            phase=off,
            hf_event=(f >= BOUNDS[k]),
            x=x,
            w=w,
            v=v,
            s=t,
            prob=prob,
            Q=Q,
            X=X,
            W=W,
            V=V,
            A=a,
            P=P,
            m=m,
            k=k,
            aux=g.a[k],
            indices=J,
            last=pick[1],
            yy=yy,
            first=first,
            second=last,
        )
    )
    return result, info, audit
