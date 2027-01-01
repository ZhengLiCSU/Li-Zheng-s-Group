"""Low-cost refinement, calibrated on independent trajectories. No test HF events used."""

from predict import *
from blocks import *
from rules import allocation, phaseplan, draw


def refine_shear(z, u, r):
    # One linear dynamics solve driven by the cubic restoring forces of the signed prediction.
    d = np.diff(u, axis=0, prepend=0.0)
    k = matrices(z)[1]
    cubic = eta * k[:, None] * d * (d / delta0) ** 2
    f = loads(z, 30, r) - D.T @ cubic
    return simulate(z, 30, r, linear=True, f=f)


def candidate(z, n, r):
    u, v = predict(z, n, r)
    b = refine_shear(z, v, r) if n == 30 else v
    return np.stack([pair(u), pair(v), pair(b)])


def calibration(n, r):
    d = cell(n, r)
    with np.load(d / "train.npz") as a, np.load(d / "calibration_inputs.npz") as b:
        Z = a["z"]
        A = b["peak"]
        T = pair(a["high"])
        Y = a["low"]
        np.testing.assert_array_equal(b["z"], Z)
        V = [augment(u, z, network(n, r)) for u, z in zip(Y, Z)]
        R = np.stack([pair(refine_shear(z, v, r) if n == 30 else v) for z, v in zip(Z, V)])
        C = np.stack([pair(Y), pair(np.stack(V)), R], 1)
        print(
            n,
            r,
            "calibration 400: peak RMSE by LF, LFNN and candidate",
            np.mean((C[112:].max(-1) - T[112:].max(1)[:, None]) ** 2, 0) ** 0.5,
            flush=True,
        )
        atomic(d / "candidate.npz", Z=Z, T=T, A=A, C=C)


def descriptors(x):
    d = x["peak"]
    n = len(d)
    j = np.argmax(abs(d), axis=1)
    a = d[np.arange(n), j]
    t = (x["at"][np.arange(n), j] - 200.0) / 200
    z = x["z"][:, :6]
    out = np.column_stack([np.log(np.maximum(abs(a), 1e-7)), np.sign(a), t, t * t, j == 0, z])
    return out


def flag(z):
    return (
        (z[:, 0] < 0.0) | (z[:, 0] > 8.0) | (np.abs(z[:, 3]) > 6.0) | (np.abs(z[:, 4]) > 5.0)
    )


def stack(x, candidates0=None):
    a = descriptors(x)
    if candidates0 is None:
        return a
    c = np.log(np.maximum(candidates0.max(-1), 1e-7)) - a[:, 0, None]
    return np.column_stack([a, c])


def regress(base, features, y, sel):
    f = features[sel]
    cen = f.mean(0)
    sd = f.std(0)
    sc = np.maximum(sd, 1e-8)
    X = np.column_stack([np.clip((f - cen) / sc, -5.0, 5.0), np.ones(len(f))])
    Y = y[sel] - base[sel]
    K = X.T @ X
    reg = 1.5 * np.eye(len(K))
    reg[-1, -1] = 0.0
    V = np.linalg.solve(K + reg, X.T)
    beta = V @ Y
    resid = (Y - X @ beta) / np.maximum(1.0 - np.einsum("ik,ki->i", X, V), 0.2)
    sigma = np.maximum(np.mean(resid * resid) ** 0.5, 1.0e-5)
    return dict(cen=cen, sc=sc, beta=beta, sigma=sigma)


def calibrate(n, r):
    d = cell(n, r)
    if not (d / "candidate.npz").is_file():
        calibration(n, r)
    with np.load(d / "candidate.npz") as a, np.load(d / "calibration_inputs.npz") as b:
        c = a["C"]
        y = np.log(a["T"].max(1))
        assert np.isfinite(y).all()
        feat = stack(b)
        base = feat[:, 0]
        ok = (np.arange(len(y)) >= 112) & (~flag(b["z"])) & (np.abs(base) < 0.32)
        assert ok.sum() >= 220
        A = regress(base, feat, y, ok)
        core = np.log(c[:, 2].max(1)) if n == 30 else base
        B = regress(core, stack(b, c), y, ok)
        print(
            n,
            r,
            "peak calibration",
            sum(ok),
            "sd screen/post",
            A["sigma"],
            B["sigma"],
            "z out of range",
            flag(b["z"]).sum(),
            flush=True,
        )
        atomic(
            d / "calibration.npz",
            **{"A" + k: v for k, v in A.items()},
            **{"B" + k: v for k, v in B.items()},
        )


@lru_cache(None)
def cal(n, r, prefix):
    with np.load(cell(n, r) / "calibration.npz") as a:
        return {k[1:]: a[k] for k in a.files if k.startswith(prefix)}


def estimate(d, n, r, c=None):
    model = cal(n, r, "A" if c is None else "B")
    F = stack(d, c)
    base = F[:, 0]
    if c is not None and n == 30:
        base = np.log(np.maximum(c[:, 2].max(1), 1.0e-7))
    q = (F - model["cen"]) / model["sc"]
    score = np.clip(q, -5.0, 5.0) @ model["beta"][:-1] + model["beta"][-1]
    ext = flag(d["z"])
    se = model["sigma"] * (
        1.0 + 0.10 * np.minimum(12.0, np.maximum(abs(q).max(1) - 2.0, 0.0) ** 2)
    )
    # Structural extrapolation is always given priority.
    mu = base + score
    if c is not None:
        pred = np.log(np.maximum(c[:, 1].max(1), 1.0e-7))
        mu = np.where(ext, pred, mu)
        if n == 45:
            # Guard against maxima outside the affine subset.
            off = np.maximum(np.log(np.maximum(c[:, 1, 1], 1.0e-7)) - mu, 0.0)
            se = np.maximum(se, np.where(off > 0.012, 0.009, 0.0))
            mu = np.where(off > 0.012, mu + off, mu)
    se = np.where(ext, np.maximum(se, 0.05), se)
    return mu, se, ext


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        calibrate(*map(int, tag.split("-")))
