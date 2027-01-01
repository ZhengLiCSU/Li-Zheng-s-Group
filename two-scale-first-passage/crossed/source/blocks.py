"""Independent pre-fit inputs, direct nonlinear benchmarks and held-out screens.
Seed sequences are disjoint for fitting, simulation and scoring. The work is restartable by block.
"""

from sampling import *
import hashlib, json

M = 4096
L = 2048
H = (32, 64)
DRAWS = 16
NDEV = 20
NTEST = 192
NREF = 64
BREF = 1024
keys = {"dev": 38110363, "ref": 51578137, "test": 99358051, "checks": 400902105}


def location(n, r, name):
    p = cell(n, r) / name
    p.mkdir(exist_ok=True)
    return p


def atomic(f, **kw):
    q = f.with_suffix(".tmp")
    with q.open("wb") as out:
        np.savez(out, **kw)
    q.replace(f)


def file(n, r, name, j):
    return location(n, r, name) / f"b{j:04d}.npz"


def data(n, r, name, j):
    with np.load(file(n, r, name, j)) as d:
        return dict(d)


def density_id(n, r):
    theta, cal = getlaw(n, r)
    return hashlib.sha256(b"".join(v.tobytes() for v in [*theta, cal])).hexdigest()


def gate(n, r):
    fn = cell(n, r) / "environment.npz"
    with np.load(fn) as a:
        assert a["seed"] == 1638491 and a["N"] == 16384


def first_times(u):
    response = np.abs(responses(u))
    series = np.stack([response[0], response[1:].max(0)])
    return np.where(series >= 1.0, np.arange(401), 401).min(1)


def one_hf(z, n, r):
    u = simulate(z, n, r)
    return np.r_[pair(u), first_times(u)]


def generate(n, r, name, j):
    gate(n, r)
    nameid = keys[name]
    out = file(n, r, name, j)
    if out.is_file():
        with np.load(out) as a:
            assert a["law"] == density_id(n, r)
        return
    count = BREF if name == "ref" else M
    t = time.perf_counter()
    d = sample(
        n, r, count, [nameid, j], extra=0 if name == "ref" else DRAWS, angles=name != "ref"
    )
    ts = time.perf_counter() - t
    if name == "ref":
        observed = np.stack([one_hf(x, n, r) for x in d["z"]])
        hf = observed[:, :2]
        y = hf.max(1) >= 1.0
        summary = dict(
            first=observed[:, 2:].astype(int),
            w=d["w"],
            hf=hf,
            affine=d["peak"],
            V=y[:, None] * d["w"],
            index=j,
            seed=nameid,
        )
    else:
        summary = dict(**d, index=j, seed=nameid)
    elapsed = time.perf_counter() - t
    atomic(out, **summary, law=density_id(n, r), time=np.array([ts, elapsed - ts]))
    if j % 5 == 0 or name == "ref":
        print(
            name,
            n,
            r,
            j,
            "screen, HF seconds",
            round(ts, 2),
            round(elapsed - ts, 2),
            flush=True,
        )


def batch(n, r, name, start=0, stride=1):
    for j in range(
        start, {"dev": NDEV, "ref": NREF, "test": NTEST, "checks": 4}[name], stride
    ):
        generate(n, r, name, j)


if __name__ == "__main__":
    name = sys.argv[1]
    n, r = map(int, sys.argv[2].split("-"))
    batch(n, r, name, *map(int, sys.argv[3:]))
