import numpy as np
from design import D
from fd_data import vkeys
from scipy.linalg import solve


def get_fit():
    t = np.load(D / "train_channels.npz")
    return t["z"], {k: t[k] for k in vkeys if k in t.files}, t["true"][:, :2][:, ::-1]


def make(z, v, k, kind):
    # z[:,0] and the two mechanical coordinates determine interpolation on the affine grid.
    a = v["peak"][:, 1 - k]
    s = v["sign"][:, 1 - k]
    j = v["time"][:, 1 - k]
    x = z[:, 0]
    d = z[:, 3]
    y = z[:, 4]
    u = d / 0.5
    r = y
    t = 2 * np.pi
    frac = lambda v: np.sin(np.pi * v) ** 2
    X = [np.ones(len(z)), x - 4.0, d, y, z[:, 2], s, np.log(a), j / 400.0]
    Z = [
        x - 4.0,
        d,
        y,
        z[:, 2],
        z[:, 1],
        np.sin(0.32 * np.pi * np.tanh(z[:, 5])),
        np.cos(0.32 * np.pi * np.tanh(z[:, 5])),
    ]
    if kind >= 1:
        X.extend([s * a, s * a**2, a**2, np.log(v["peak"][:, k]), z[:, 1], z[:, 5]])
    if kind >= 2:
        X.extend([s * g for g in Z] + [s * a * g for g in Z])
    if kind >= 3:
        X.extend(
            [frac(u), frac(r), frac(40 * x), np.sin(t * u), np.sin(t * r), np.sin(40 * t * x)]
        )
    if kind >= 4:
        X.extend([np.cos(0.015 * t * j * 0.05), np.sin(0.015 * t * j * 0.05)])
        X.extend([Z[q] * Z[b] for q in range(len(Z)) for b in range(q + 1)])
    return np.column_stack(X)


def fitX(z, v, y, k, kind, ridge, wd, adv):
    X = make(z, v, k, kind)
    orig = v["peak"][:, 1 - k]
    useful = (z[:, 0] >= 0) & (z[:, 0] <= 8) & (abs(z[:, 3]) <= 6) & (abs(z[:, 4]) <= 5)
    X = X[useful]
    err = np.log(y[useful, k] / orig[useful])
    cen = X.mean(0)
    std = X.std(0)
    cen[0] = 0
    std[0] = 1.0
    std[std < 1.0e-8] = 1.0
    X = (X - cen) / std
    weight = np.ones(len(X))
    weight *= np.exp(-0.5 * (np.log(orig[useful]) / wd) ** 2).clip(0.025, 1.0)
    if adv:
        weight *= np.where(orig[useful] >= v["peak"][useful, k], 1.0, 0.25)
    weight /= weight.mean()
    cov = X.T @ (weight[:, None] * X) + np.diag([1.0e-3] + [ridge] * (X.shape[1] - 1))
    R = solve(cov, X.T * weight, assume_a="pos")
    beta = R @ err
    loo = (err - X @ beta) / (1.0 - np.sum(R.T * X, 1))
    return cen, std, beta, np.sqrt(np.mean(loo**2 * weight))
