"""Response-history control: linearized mechanics, signed ridge discrepancies and tanh network."""

from sampling import *
from impulse import local, runmat, fill, rfft, irfft


@lru_cache(None)
def coefficients():
    with np.load(D0 / "lf100.npz") as lf, np.load(D0 / "array100.npz") as a:
        assert lf["dt"] == 0.1
        return (
            lf["Wout"],
            lf["Wload"],
            lf["points"],
            rfft(np.ascontiguousarray(a["G"], np.float32), 400).view(np.float32),
            a["bias"],
            np.arange(-7.0, 7.1),
            np.arange(-6.0, 6.1, 2.0),
        )


def linear(z, n, r):
    if n == 30:
        return simulate(z, n, r, linear=True)
    L, B, pts, A, q, ss, dd = coefficients()
    tab, co, b = local(A, q, z[3], z[4], ss, dd)
    v = loads(z, n, r)[pts, 2::2].copy()
    v[:, 0] += 0.25 * (1.5 * v[:, 0] - 0.5 * v[:, 1])
    x = rfft((B @ v).astype("f4"), 400)
    y = irfft(runmat(tab, co, x), 400)
    return fill(L @ y, b, 2)


def feat(u, z):
    x = responses(u)[1:].T
    x0 = x[:, 1::4] if u.shape[0] == 45 else x[:, ::3]
    v = np.diff(x0, axis=0, prepend=0.0)
    a = np.diff(v, axis=0, prepend=0.0)
    T = np.broadcast_to(z[[0, 1, 3, 4]], (401, 4))
    return np.column_stack([x0, v, a, T])


def train(X, Y, path):
    import torch

    torch.manual_seed(62012691)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    center = X.mean(0)
    scale = X.std(0)
    offset = Y.mean(0)
    ys = Y.std(0)
    Z = (X - center) / scale
    T = (Y - offset) / ys
    Q = np.column_stack([Z, np.ones(len(Z))])
    R = np.linalg.solve(Q.T @ Q + 0.01 * np.eye(Q.shape[1]), Q.T @ T)
    x = torch.tensor(Z, dtype=torch.float32)
    y = torch.tensor(T - Q @ R, dtype=torch.float32)
    model = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, Y.shape[1])
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 80, eta_min=0.0002)
    for epoch in range(80):
        for idx in torch.randperm(x.shape[0]).split(1024):
            loss = (model(x[idx]) - y[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        W1 = model[0].weight.numpy().T.astype(float) / scale[:, None]
        b1 = model[0].bias.numpy().astype(float) - center @ W1
        W2 = model[2].weight.numpy().T.astype(float) * ys
        b2 = model[2].bias.numpy().astype(float) * ys
    S = R[:-1] * ys / scale[:, None]
    intercept = R[-1] * ys + offset + b2 - center @ S
    np.savez(path, linear=S, intercept=intercept, hidden=W1, bias=b1, readout=W2)


@lru_cache(None)
def network(n, r):
    with np.load(cell(n, r) / "signed.npz") as f:
        return dict(f)


def augment(u, z, p):
    H = feat(u, z)
    y = H @ p["linear"] + p["intercept"] + np.tanh(H @ p["hidden"] + p["bias"]) @ p["readout"]
    y[0] = 0.0
    return u + delta0 * y.T.cumsum(axis=0)


def predict(z, n, r):
    u = linear(z, n, r)
    return u, augment(u, z, network(n, r))


def candidates(z, n, r):
    u, v = predict(z, n, r)
    return np.stack([pair(u), pair(v)])


def training(n, r):
    t0 = time.perf_counter()
    d = cell(n, r)
    with np.load(d / "calibration_inputs.npz") as a:
        z = a["z"]
    dest = d / "train.npz"
    if not dest.is_file():
        low = []
        high = []
        for i, row in enumerate(z):
            low.append(linear(row, n, r))
            high.append(simulate(row, n, r))
        np.savez(dest, z=z, low=low, high=high)
    with np.load(dest) as a:
        U = a["low"]
        Y = a["high"]
        np.testing.assert_array_equal(z, a["z"])
    fit = 112
    if not (d / "signed.npz").is_file():
        X = np.vstack([feat(u, x) for u, x in zip(U[:fit], z)])
        T = np.vstack([responses(y - u)[1:].T for u, y in zip(U[:fit], Y[:fit])])
        train(X, T, d / "signed.npz")
    V = np.stack([augment(u, x, network(n, r)) for u, x in zip(U, z)])

    def metrics(a):
        P = pair(a)[fit:].max(1)
        H = pair(Y)[fit:].max(1)
        return 100 * np.array(
            [
                np.linalg.norm((a - Y)[fit:]) / np.linalg.norm(Y[fit:]),
                np.sqrt(np.mean((P - H) ** 2)),
                np.mean((P >= 1.0) != (H >= 1.0)),
            ]
        )

    print(
        "linearity and signed prediction: relative history error, normalized peak error, classification (%)",
        n,
        r,
        metrics(U),
        metrics(V),
        "wall",
        time.perf_counter() - t0,
        flush=True,
    )
    with np.load(d / "calibration_inputs.npz") as a:
        M = np.max(abs(a["peak"]), axis=1)
        H = pair(Y).max(1)
        print(
            "affine vs HF",
            n,
            r,
            "p05 p50 p95",
            np.percentile((M - H) * 100, [5, 50, 95]),
            "rmse",
            np.mean((M - H) ** 2) ** 0.5,
            "missed",
            np.sum((M < 1) & (H >= 1)),
            "false",
            np.sum((M >= 1) & (H < 1)),
            flush=True,
        )
    np.savez(
        d / "netcheck.npz",
        summary=np.stack([metrics(U), metrics(V)]),
        base=M,
        hf=pair(Y),
        lf=pair(U),
        nn=pair(V),
    )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        n, r = map(int, tag.split("-"))
        training(n, r)
