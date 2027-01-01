"""Analytic centering of environmental likelihood and conditional harmonic controls."""

from candidate import *
from scipy.special import logsumexp

G = 384
DENS = 264
DB = DENS + 3
ARMS = {"common": (0, 0), "environment": (G, 0), "harmonic": (0, G), "split": (192, 192)}
GRID = np.array([1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 0.003, 0.01])


def density(z, outer, mix):
    p, m, C = mix
    z = z[:, :6]
    logs = []
    raw = []
    for u, mat in zip(m, C):
        y = z - u
        P = np.linalg.inv(mat)
        a = y @ P
        logs.append(-0.5 * ((a * y).sum(1) + np.linalg.slogdet(mat)[1]))
        b = y[:, 1:] @ np.linalg.inv(np.linalg.cholesky(mat[1:, 1:])).T
        t = a[:, 0] / np.sqrt(P[0, 0])
        B = np.c_[np.ones(len(z)), b, (b * b - 1.0) / np.sqrt(2.0)]
        raw.append((t, B))
    logs = np.stack(logs, 1)
    prob = logsumexp(logs + np.log(p), axis=1)
    base = np.exp(logs - prob[:, None]) * outer[:, None]
    out = []
    for j, (x, b) in enumerate(raw):
        for shift, wid in ((-0.32, 0.93), (0.32, 0.93)):
            f = base[:, j] * np.exp(0.5 * (x * x - ((x - shift) / wid) ** 2)) / wid
            y = b * f[:, None]
            y[:, 0] -= 1.0
            out.append(y)
    out = np.column_stack(out)
    assert np.isfinite(out).all() and out.shape[1] == DENS
    return out


def fields(z, mods, theta):
    p, m, C = theta
    results = []
    avgs = []
    pred = []
    zero = []
    for mod in mods:
        w, b, A, a = [mod[k] for k in ("W", "b", "A", "a")]
        x = z[:, :6] @ w + b
        u = m @ w + b
        v = np.einsum("bid,id->bd", C @ w, w)
        if mod["activation"] == "cos":
            F = np.cos(x)
            Q = np.cos(u) * np.exp(-0.5 * v)
        else:
            assert mod["activation"] == "gauss"
            F = np.exp(-0.5 * x * x)
            Q = np.exp(-0.5 * u * u / (1.0 + v)) / np.sqrt(1.0 + v)
        mu = p @ Q
        pred.append(F @ A + a)
        zero.append(mu @ A + a)
        order = np.argsort(-(A**2).sum(1), kind="stable")
        results.append(F[:, order])
        avgs.append(mu[order])
    Z = np.stack(results, axis=2).reshape(len(z), -1)
    mean = np.stack(avgs, axis=1).ravel()
    return np.column_stack([np.ones(len(z))] + pred + [Z]), np.concatenate(
        [np.ones(1)] + zero + [mean]
    )


def common(d, scale, theta):
    return np.c_[d["angle"][:, None] * d["w"] / scale, density(d["z"], d["outer"], theta)]


def controls(d, scale, theta, mods):
    B = common(d, scale, theta)
    F, E = fields(d["z"], mods, theta)
    coarse = d["outer"][:, None] * F[:, :G] - E[:G]
    h = d["delta"][:, None] * d["w"] / scale
    harmonic = np.c_[
        h, np.sign(d["delta"])[:, None] * np.sqrt((h * h).mean(1))[:, None] * F[:, 1 : G - 2]
    ]
    X = np.column_stack([B, coarse, harmonic])
    assert X.shape == (len(F), DB + G + G) and np.isfinite(X).all()
    return X


def indices(a, b):
    return np.r_[np.arange(DB + a), DB + G + np.arange(b)].astype(int)


def first(d, n, r):
    m, s, _ = estimate(d, n, r)
    return ndtr(m / s)


def normw(w, scale):
    return np.sqrt(np.mean((w / scale) ** 2, 1))


def precision_arms(X, beta):
    return (X.mean(0) @ beta.reshape(X.shape[1], -1)).reshape(len(ARMS), 3)


def components(n, r):
    path = cell(n, r)
    with np.load(path / "fit.npz") as a:
        scale, coef, selected = a["scale"], a["coef"], str(a["selected"])
    assert selected in ["environment", "harmonic"]
    mods = []
    for s in ["cos", "gauss"]:
        with np.load(path / (s + ".npz")) as a:
            mods.append(dict(a))
    return getlaw(n, r)[0], scale, mods, coef, selected
