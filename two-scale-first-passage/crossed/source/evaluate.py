"""One paired assessment, sharing selections across four control allocations."""

from features import *
from scipy.special import ndtr

PILOTS = 6


def sub(d, idx):
    return {k: d[k][idx] for k in ("peak", "z", "at", "w")}


def sample_fixed(score, size, rng, guard=0.02):
    q = allocation(score, size, guard)
    assert abs(q.sum() - size) < 5e-8
    assert np.min(q) >= guard * size / len(q) - 1e-12 and q.max() <= 1.0
    order = rng.permutation(len(q))
    u = float(rng.random())
    J = draw(phaseplan(q, order), u)
    assert len(J) == size and len(np.unique(J)) == size
    return J, q, u


def priority(m, s, extrap, w):
    # A Gaussian central part plus a heavier tail for a poorly predicted peak.
    x = np.minimum(10000.0, abs(m) / s)
    z = np.maximum(0.00000001, np.sqrt(ndtr(x) * ndtr(-x)) + 0.04 / (1.0 + (0.18 * x) ** 2))
    z = np.where(extrap, np.maximum(z, 0.02), z)
    return w * z


def revise(m, s, d, pilot, obs):
    # The pilot peak corrections inform nearby inputs before final probabilities are drawn.
    z = d["z"][:, :6]
    dist = ((z[:, None] - z[pilot][None, :]) ** 2).sum(-1) / 6.0
    same = np.argmax(abs(d["peak"]), axis=1) == 0
    cross = same[:, None] != same[pilot][None, :]
    dist += 3.0 * cross
    dist += (
        (np.clip(m, -0.02, 0.02)[:, None] - np.clip(m[pilot], -0.02, 0.02)[None, :]) / 0.012
    ) ** 2
    K = np.exp(-0.5 * dist)
    err = np.clip((np.log(obs[:, :2].max(1)) - m[pilot]) / s[pilot], -3.0, 3.0)
    return m + s * (K @ err) / (2.0 + K.sum(1))


def time_ratios(n, r):
    # These fractions only scale zero-mean controls and are fixed before assessment.
    with np.load(cell(n, r) / "calibration_inputs.npz") as b:
        d = dict(b)
    assert d["z"].shape == (512, 6 + 32 * r)
    a = d["w"] * first(d, n, r)[:, None]
    return (d["timing"].T @ a) / a.sum(0)


def secondary(d, alpha, S, C, idx, rho, hf, p, obs, split_adjust, terminal):
    # All components use the same pilot information and final inclusion probabilities.
    u = d["timing"].astype(float)
    T = u * S[:, None]
    init = (T.T @ d["w"]) / M - alpha * split_adjust[None]
    w = d["w"][idx] / rho[idx, None]
    shift = ((C - S[idx])[:, None] * u[idx]).T @ w / M
    ii = idx[hf]
    time = obs[:, 2:]
    earliest = time.min(1)
    y = np.stack(
        [earliest <= 200, earliest <= 300, (earliest <= 400) & (time[:, 0] <= time[:, 1])], 1
    ).astype(float)
    zz = (y - C[hf, None] * u[ii]).T @ (w[hf] / p[hf, None]) / M
    t = init + shift + zz
    ans = np.stack([t[0], t[1], terminal, t[2], terminal - t[2]])
    np.testing.assert_allclose(ans[3] + ans[4], ans[2], atol=1.0e-14)
    return ans


def fit_digest(n, r):
    path = cell(n, r)
    dig = hashlib.sha256()
    for f in ["environment", "calibration", "signed", "fit", "cos", "gauss"]:
        with np.load(path / (f + ".npz")) as t:
            for k in sorted(t.files):
                dig.update(t[k].tobytes())
    return dig.hexdigest()


def paired(n, r, j, parts, alpha, modelid, name="test"):
    start = time.perf_counter()
    dest = file(n, r, "paired" if name == "test" else "preflight", j)
    if dest.exists():
        with np.load(dest) as q:
            assert q["digest"] == modelid and q["index"] == j and q["seed"] == keys[name]
        return
    generate(n, r, name, j)
    d = data(n, r, name, j)
    assert d["law"] == density_id(n, r)
    assert d["seed"] == keys[name] and j == d["index"]
    theta, scale, mods, beta, selected = parts
    t0 = time.perf_counter()
    m, s, extension = estimate(d, n, r)
    S = ndtr(m / s)
    initial = S @ d["w"] / M
    X = controls(d, scale, theta, mods)
    adjust = precision_arms(X, beta) * scale
    t1 = time.perf_counter()
    seeds = [[keys[name], n, r, j, 71349, v] for v in [0, 1, 2]]
    W = normw(d["w"], scale)
    J, rho, u = sample_fixed(priority(m, s, extension, W), L, np.random.default_rng(seeds[0]))
    x = sub(d, J)
    t2 = time.perf_counter()
    P = np.stack([candidate(z, n, r) for z in x["z"]])
    if not np.isfinite(P).all():
        raise ValueError("nonfinite peak")
    t3 = time.perf_counter()
    m1, s1, ext = estimate(x, n, r, P)
    scores = priority(m1, s1, ext, W[J] / rho[J])
    idx = np.arange(L)
    order = np.lexsort((idx, -scores, -ext.astype(int)))
    pilots = order[:PILOTS]
    remaining = np.setdiff1d(idx, pilots)
    t4 = time.perf_counter()
    observations = np.stack([one_hf(x["z"][i], n, r) for i in pilots])
    t5 = time.perf_counter()
    m2 = revise(m1, s1, x, pilots, observations)
    C = ndtr(m2 / s1)
    C[pilots] = observations[:, :2].max(1) >= 1.0
    mid = (C - S[J]) @ (x["w"] / rho[J, None]) / M
    finalrank = priority(m2, s1, ext, W[J] / rho[J])
    t6 = time.perf_counter()
    results = []
    corr = []
    secondary_out = []
    time_hf = []
    details = {}
    seen = {}
    for k, h in enumerate(H):
        v, prob, phase = sample_fixed(
            finalrank[remaining], h - PILOTS, np.random.default_rng(seeds[k + 1])
        )
        hf = np.r_[pilots, remaining[v]]
        p = np.ones(L)
        p[remaining] = prob
        assert len(hf) == h and np.min(p) > 0 and abs(p.sum() - h) < 5.0e-8
        actual = 0
        obs = []
        a = time.perf_counter()
        for i in hf[PILOTS:]:
            if i not in seen:
                seen[i] = one_hf(x["z"][i], n, r)
                actual += 1
            obs.append(seen[i])
        b = time.perf_counter()
        obs = np.vstack([observations, obs])
        Y = (obs[:, :2].max(1) >= 1.0).astype(float)
        assert np.all(Y == (obs[:, 2:].min(1) <= 400))
        hf_term = (Y - C[hf]) @ (x["w"][hf] / (rho[J[hf]] * p[hf])[:, None]) / M
        q = initial + mid + hf_term - adjust
        results.append(q)
        corr.append(hf_term)
        if alpha is not None:
            secondary_out.append(
                secondary(d, alpha, S, C, J, rho, hf, p, obs, adjust[-1], q[-1])
            )
        time_hf.append([b - a, actual])
        details.update(
            {
                f"idx{h}": J[hf],
                f"obs{h}": obs,
                f"pi{h}": p[hf],
                f"phase{h}": phase,
                f"phat{h}": C[hf],
                f"mass{h}": p.sum(),
                f"floor{h}": p[remaining].min(),
            }
        )
    results = np.stack(results)
    np.testing.assert_allclose(
        results - results[:, :1],
        np.broadcast_to(adjust[:1] - adjust, results.shape),
        atol=1e-13,
    )
    assert np.isfinite(results).all()
    stop = time.perf_counter()
    atomic(
        dest,
        **details,
        seed=d["seed"],
        index=j,
        digest=modelid,
        adjust=adjust,
        initial=initial,
        mid=mid,
        corr=corr,
        p=results,
        aux=np.array(secondary_out),
        candidate=J,
        rho=rho[J],
        rho_min=rho.min(),
        rho_sum=rho.sum(),
        phase=u,
        extrapolated=ext.sum(),
        auxiliary=int(d["sample"].sum()) * DRAWS,
        seconds=[
            d["time"][0],
            t1 - t0,
            t2 - t1,
            t3 - t2,
            t4 - t3,
            t5 - t4,
            t6 - t5,
            stop - t6,
        ],
        hf_times=time_hf,
    )
    if j % 4 == 0 or name != "test":
        print(
            name,
            n,
            r,
            j,
            "HF unique",
            len(seen) + PILOTS,
            "time, screen/candidate/HF/total",
            *np.round(
                [d["time"][0], t3 - t2, t5 - t4 + sum(t[0] for t in time_hf), stop - start], 2
            ),
            flush=True,
        )


def run(n, r, name, lo=0, step=1, stop=None):
    gate(n, r)
    position = components(n, r)
    stamp = fit_digest(n, r)
    alpha = time_ratios(n, r) if (n, r) == (45, 3) else None
    if alpha is not None:
        print("time control fractions", np.round(alpha, 3), flush=True)
    count = NTEST if name == "test" else 4
    if stop is not None:
        count = min(stop, count)
    for j in range(lo, count, step):
        paired(n, r, j, position, alpha, stamp, name)


if __name__ == "__main__":
    n, r = map(int, sys.argv[2].split("-"))
    run(n, r, sys.argv[1], *map(int, sys.argv[3:]))
