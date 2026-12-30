"""Fit the screening law on independent affine development histories. No HF responses used."""

from sampling import *


def mix(left, right, mass):
    a, b, c = left
    d, e, f = right
    return (np.r_[a * (1.0 - mass), d * mass], np.vstack([b, e]), np.concatenate([c, f]))


def initial(n):
    if n == 30:
        m = [3.55, 0.35, 2.15, -1.55, -0.3, 0.0]
        s = [0.75, 1.18, 1.2, 1.35, 1.16, 1.16]
    else:
        m = [4.40, 0.5, 1.04, -0.92, -0.15, -0.10]
        s = [1.05, 1.15, 1.36, 1.22, 1.13, 1.14]
    return np.ones(1), np.array([m]), np.diag(np.square(s))[None]


def refine(n, r, N=16384):
    start = time.perf_counter()
    folder = cell(n, r)
    law0 = initial(n)
    theta = law0
    for j in range(2):
        fn = folder / f"fit{j}.npz"
        if not fn.is_file():
            rng = np.random.default_rng([1638491, n, r, j])
            z = sampleenv(N, theta, rng)
            s = probabilities(n, r, z).sum(1)
            np.savez(fn, z=z, s=s)
        with np.load(fn) as a:
            z, s = a["z"], a["s"]
        p = -np.expm1(-s)
        w = relwind(z) / ratio(z, theta)[:, None]
        sc = (w * p[:, None]).mean(0)
        risk = np.linalg.norm(w / sc, axis=1) * p
        ess = risk.sum() ** 2 / np.dot(risk, risk)
        print(
            "CE",
            j,
            n,
            r,
            sc,
            "ESS",
            ess,
            "mean",
            np.round((risk @ z) / risk.sum(), 3),
            "seconds",
            round(time.perf_counter() - start, 2),
            flush=True,
        )
        assert np.all(sc > 0) and ess > 300
        pars = em(z, risk, k=11, seed=92821 + j, iterations=38, reg=0.016)
        theta = mix(pars, law0, 0.13 if j == 0 else 0.032)
    np.savez(
        folder / "environment.npz",
        pi=theta[0],
        means=theta[1],
        cov=theta[2],
        scale=sc,
        N=N,
        seed=1638491,
    )
    dat = sample(n, r, 512, [879522017, 0])
    np.savez(folder / "calibration_inputs.npz", **dat)
    s = abs(dat["peak"]).max(1) >= 1.0
    print(
        "check",
        n,
        r,
        (s @ dat["w"]) / len(s),
        "rel sd per input",
        np.std(s[:, None] * dat["w"] / sc, 0),
        "max",
        np.max(s[:, None] * dat["w"] / sc, 0),
        flush=True,
    )


if __name__ == "__main__":
    for t in sys.argv[1:]:
        n, r = map(int, t.split("-"))
        refine(n, r)
