"""Select the penalty and single-scale allocation before opening any test or reference file."""

from features import *


def gram(x):
    n = len(x)
    z = x - x.mean(0)
    return z.T @ z / n


def fitfield(z, a, t, kind, seed, epochs=150):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    cen = z.mean(0)
    sd = z.std(0)
    V = torch.from_numpy(((z - cen) / sd).astype("f"))
    M = torch.from_numpy(a.astype("f")[:, None])
    T = torch.from_numpy((t - t.mean(0)).astype("f"))
    fc = nn.Linear(6, 192)
    with torch.no_grad():
        fc.weight[:, 0] *= 7.0 if kind == "cos" else 5.0
        k = np.pi if kind == "cos" else 1.0
        fc.bias.uniform_(-k, k)
    proj = nn.Linear(192, 3)
    opt = torch.optim.AdamW(
        [*fc.parameters(), *proj.parameters()], lr=0.003, weight_decay=0.003
    )
    for ep in range(epochs):
        if ep in (int(0.62 * epochs), int(0.88 * epochs)):
            for group in opt.param_groups:
                group["lr"] *= 0.35
        for idx in torch.randperm(len(z)).split(4096):
            s = fc(V[idx])
            F = torch.cos(s) if kind == "cos" else torch.exp(-0.5 * s * s)
            loss = (M[idx] * proj(F) - T[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*fc.parameters(), *proj.parameters()], 1.0)
            opt.step()
        if ep in (0, 49, 99, epochs - 1):
            print(
                kind,
                "epoch",
                ep,
                "final minibatch MSE",
                round(float(loss.detach()), 6),
                flush=True,
            )
    w = fc.weight.detach().numpy().T.astype(float) / sd[:, None]
    b = fc.bias.detach().numpy().astype(float) - cen @ w
    return dict(
        W=w,
        b=b,
        A=proj.weight.detach().numpy().T.astype(float),
        a=proj.bias.detach().numpy().astype(float),
        activation=kind,
        epochs=epochs,
        seed=seed,
    )


def fit0(d, scale, theta, y):
    B = common(d, scale, theta)
    raw = d["delta"][:, None] * d["w"] / scale
    X = np.c_[B, raw]
    # Remove the fitted part predictable by common terms and the three basic harmonic terms.
    v = gram(np.c_[y, X])
    A = v[3:, 3:].copy()
    A.flat[:: len(A) + 1] += 0.0001
    return y - X @ np.linalg.solve(A, v[3:, :3])


def fit_ridge(tr, val, idx, penalty):
    I = 3 + idx
    a = tr[np.ix_(I, I)].copy()
    y = tr[I, :3]
    penalty_weights = np.maximum(0.005, np.diag(a))
    penalty_weights[:DB] = 1.0
    a.flat[:: len(a) + 1] += penalty * penalty_weights
    b = np.linalg.solve(a, y)
    v = val[np.ix_(I, I)]
    risk = np.diag(val[:3, :3]) + np.sum(b * (v @ b - 2.0 * val[I, :3]), 0)
    return b, risk.mean()


def fitcell(n, r):
    t0 = time.perf_counter()
    d = cell(n, r)
    theta = getlaw(n, r)[0]
    gate(n, r)
    batches = [data(n, r, "dev", k) for k in range(20)]
    for j, b in enumerate(batches):
        assert b["law"] == density_id(n, r) and b["index"] == j and b["seed"] == keys["dev"]
    T = np.vstack([q["w"] * first(q, n, r)[:, None] for q in batches])
    scale = T[: 16 * M].mean(0)
    assert np.isfinite(scale).all() and (scale > 0).all()
    Y = T / scale
    train = {
        k: np.concatenate([d0[k] for d0 in batches[:16]], axis=0)
        for k in ("z", "outer", "delta", "w", "angle")
    }
    u = fit0(train, scale, theta, Y[: 16 * M])
    print(
        "fit",
        n,
        r,
        "scale",
        scale,
        "stage0",
        u.std(0),
        "wall",
        time.perf_counter() - t0,
        flush=True,
    )
    mods = []
    for j, kind in enumerate(("cos", "gauss")):
        f = d / (kind + ".npz")
        if not f.is_file():
            mod = fitfield(train["z"][:, :6], train["outer"], u, kind, seed=822713 + j)
            atomic(f, **mod)
        with np.load(f) as f0:
            mods.append(dict(f0))
    del train, u
    # No candidate penalty is needed here: the two directional integrals are available for all inputs.
    # The candidate and final corrections are identical for all allocations.
    moment = np.zeros((2, 3 + DB + 2 * G, 3 + DB + 2 * G))
    avg = np.zeros((2, moment.shape[1]))
    for j, q in enumerate(batches):
        X = controls(q, scale, theta, mods)
        A = np.column_stack([Y[j * M : (j + 1) * M], X])
        i = int(j >= 16)
        moment[i] += A.T @ A
        avg[i] += A.sum(0)

    def centered(s):
        size = M * len(batches) if s is None else (4 if s else 16) * M
        y = avg.sum(0) if s is None else avg[s]
        v = moment.sum(0) if s is None else moment[s]
        return v / size - np.outer(y / size, y / size)

    tr, val, full = centered(0), centered(1), centered(None)
    out = []
    coef = np.zeros((DB + 2 * G, len(ARMS), 3))
    for j, (name, limits) in enumerate(ARMS.items()):
        idx = indices(*limits)
        scores = np.array([fit_ridge(tr, val, idx, t)[1] for t in GRID])
        i = int(scores.argmin())
        beta, trainerr = fit_ridge(full, full, idx, GRID[i])
        coef[idx, j] = beta
        out.append((scores[i], GRID[i], trainerr, *scores))
        print(
            name,
            "prediction rms SD, %",
            round(100 * np.sqrt(scores[i] / M), 6),
            "penalty",
            GRID[i],
            flush=True,
        )
    chosen = ["environment", "harmonic"][int(np.argmin([out[1][0], out[2][0]]))]
    atomic(
        d / "fit.npz",
        scale=scale,
        coef=coef,
        score=np.array(out),
        arms=list(ARMS),
        selected=chosen,
        ridge=GRID,
    )
    print("development selection", n, r, chosen, "wall", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        fitcell(*map(int, name.split("-")))
