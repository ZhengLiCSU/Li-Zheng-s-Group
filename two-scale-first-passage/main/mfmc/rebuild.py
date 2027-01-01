"""Reconstruct Table 7 from separation of the fitting and evaluation populations.

Use --inputs DIR to start from per-input weights and peaks. Without it, use
covariance sufficient statistics. Neither route uses Table 7 estimates or the
archived allocations as inputs to the calculations.
"""

from pathlib import Path
from collections import Counter
from itertools import permutations
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, csv, hashlib, json, sys
import numpy as np
from nested_frame import N, D, strata, nom, groups, moments, allocate, conditional, checkone

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TARGET = ROOT / "expected"
METHODS = [
    "Direct HF IS",
    "Nested MFMC",
    "Stratified MFMC",
    "Common controls only",
    "384 environmental terms",
    "384 harmonic terms",
    "192 terms of each type",
]
SPEEDS = (50, 45, 40)
OUT = []
TALLY = []
ALLOC = []
DEV = []
CI = []
DIAGNOSTIC = []
LEDGER = {}


def write(path, cols, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def check_csv(path, expected, keys):
    def read(p):
        with p.open(encoding="utf-8-sig") as f:
            it = csv.reader(f)
            hdr = next(it)
            rows = list(it)
            g = {tuple(r[:keys]): np.array(r[keys:], float) for r in rows}
            assert len(g) == len(rows)
            return hdr, g

    a, b = read(path)
    x, y = read(expected)
    assert a == x and b.keys() == y.keys(), (path, a, x)
    for key, row in b.items():
        np.testing.assert_allclose(row, y[key], rtol=1e-10, atol=5e-17)
    LEDGER[path.stem + "_rows"] = len(b)
    LEDGER[path.stem + "_max_abs_diff"] = max(float(abs(v - y[k]).max()) for k, v in b.items())


def finite_population_identity():
    y = np.array([0.9, 3.4, 2.0, -0.7, 0.9, 1.0])
    x = np.array([0.1, 3.0, 1.8, -0.2, -0.3, 2.0])
    p = np.array(list(permutations(range(len(y)))))
    for b in (0.0, 0.45, 1.0, 1.33):
        for h, n in [(1, 4), (2, 6), (4, 4), (2, 3)]:
            vals = y[p[:, :h]].mean(1) + b * (x[p[:, :n]].mean(1) - x[p[:, :h]].mean(1))
            v = (1 / h - 1 / n) * np.var(y - b * x, ddof=1) + (1 / n - 1 / len(y)) * np.var(
                y, ddof=1
            )
            np.testing.assert_allclose(vals.mean(), y.mean(), atol=2e-15)
            np.testing.assert_allclose(vals.var(), v, atol=2e-15)
    LEDGER["exhaustive_finite_populations"] = 16


class Samples:
    def __init__(self, folder):
        self.folder = folder
        if folder is not None:
            with (folder / "row_checks.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.ids = {(int(t["groups"]), int(t["group_id"])): t for t in rows}
            assert len(self.ids) == len(rows) == 1300
            assert len({t["original_input_sha256"] for t in rows}) == len(rows)
            assert len({t["exported_matrix_sha256"] for t in rows}) == len(rows)

    def matrices(self, g, keys=None):
        for start in range(0, g, 40):
            chunk = np.load(self.folder / f"inputs_{g}_{start:04d}.npy", mmap_mode="r")
            assert chunk.shape == (min(40, g - start), 6, N)
            for j, x in enumerate(chunk):
                i = start + j
                row = self.ids[g, i]
                if keys is not None:
                    assert keys[i] == row["original_input_sha256"]
                assert hashlib.sha256(x.tobytes()).hexdigest() == row["exported_matrix_sha256"]
                assert np.isfinite(x).all() and (x[:3] > 0).all()
                w = x[:3].T.copy()
                q = np.c_[w * (x[4] >= 1)[:, None], w * (x[5] >= 1)[:, None]]
                yield i, x[3], q

    def inputs(self, g, simulate=False, plans=None):
        with np.load(DATA / ("nested_design.npz" if g == 20 else f"nested_{g}.npz")) as file:
            if g != 20:
                ids = file["hash_id"]
            saved = {k: file[("dev" if g == 20 else "mom") + str(k)] for k in strata}
            if self.folder is None:
                return saved, None if g == 20 else file["mu"]
            mats = {k: np.empty_like(saved[k]) for k in strata}
            mu = np.empty((g, 3))
            if simulate and g != 20:
                obs = {
                    k: (file["actual_mean" + str(k)], file["actual_var" + str(k)])
                    for k in strata
                }
            for i, key, q in self.matrices(g, None if g == 20 else ids):
                mu[i] = q[:, :3].mean(0)
                for k in strata:
                    v = groups(key, q, k)
                    mats[k][i] = moments(v)
                    if simulate and g != 20:
                        beta, plan = plans[k]
                        trials = checkone(g, i, k, v, plan, beta)
                        np.testing.assert_allclose(
                            trials.mean(1), obs[k][0][i], rtol=1e-11, atol=1e-18
                        )
                        np.testing.assert_allclose(
                            trials.var(1), obs[k][1][i], rtol=1e-9, atol=1e-25
                        )
                if i % 128 == 127:
                    print("Group audit", g, i + 1, flush=True)
            for k in strata:
                np.testing.assert_allclose(mats[k], saved[k], rtol=2e-12, atol=2e-24)
            if g != 20:
                np.testing.assert_allclose(mu, file["mu"], rtol=2e-12)
            return mats, mu


def fit(samples, dest):
    cov, _ = samples.inputs(20)
    plans = {}
    for k, m in cov.items():
        assert m.shape == (20, 3, k, 3)
        vy, c, vx = m.mean(0)
        beta = np.divide(c, vx, out=np.zeros_like(c), where=vx > 0)
        A = ((vy - beta * c) / nom**2).sum(1)
        B = (beta**2 * vx / nom**2).sum(1)
        assert ((A >= 0) & (B >= 0)).all()
        for j in range(k):
            for s, z in enumerate(SPEEDS):
                DEV.append([k, j + 1, z, vy[j, s], c[j, s], vx[j, s], beta[j, s], A[j], B[j]])
        plan = []
        for n, h in D:
            H = allocate(A, h, np.ones(k))
            M = allocate(B, n, H)
            assert np.all(H <= M) and H.sum() == h and M.sum() == n and np.all(M <= N // k)
            plan.append(np.stack((H, M)))
            for j in range(k):
                ALLOC.append([k, n, h, j + 1, *beta[j], H[j], M[j]])
        plans[k] = beta, np.stack(plan)
    # Check against the original plans only after both designs have been refitted.
    with np.load(DATA / "nested_design.npz") as q:
        for k, (beta, plan) in plans.items():
            np.testing.assert_allclose(beta, q["beta" + str(k)], rtol=1e-11)
            np.testing.assert_array_equal(plan, q["plan" + str(k)])
    write(
        dest / "development.csv",
        [
            "strata",
            "stratum",
            "speed_m_s",
            "var_y",
            "cov_yx",
            "var_x",
            "beta",
            "relative_residual_all_speeds",
            "relative_projection_all_speeds",
        ],
        DEV,
    )
    write(
        dest / "nested_allocation.csv",
        [
            "strata",
            "n",
            "h",
            "stratum",
            "beta50",
            "beta45",
            "beta40",
            "HF_in_stratum",
            "proxy_in_stratum",
        ],
        ALLOC,
    )
    check_csv(dest / "nested_allocation.csv", TARGET / "nested_allocation.csv", 4)
    return plans


def intervals(g, mean, v, ref):
    # Resample independent input groups and reference groups separately. Retain
    # common replicates across the seven methods and the 18 settings per sample.
    p = ref.mean(0)
    scores = 100 * np.sqrt((((mean - p) ** 2 + v) / p**2).mean((0, 2, 3)))
    ctr = mean - p
    x = np.stack([ctr.mean(2), (ctr**2 + v).mean(2)], axis=3).reshape(g, -1)
    rng = np.random.default_rng(440134 + g)
    statistics = []
    for _ in range(250):
        r = rng.multinomial(g, np.ones(g) / g, size=200) / g
        t = rng.multinomial(len(ref), np.ones(len(ref)) / len(ref), size=200) / len(ref)
        a = (r @ x).reshape(200, 7, 3, 2)
        b = (t @ ref)[:, None, :]
        d = b - p
        risk = ((a[..., 1] - 2 * a[..., 0] * d + d * d) / b**2).mean(-1)
        assert (risk > 0).all()
        statistics.append(100 * (1 - np.sqrt(risk[:, 6:] / risk[:, :6])))
    l, u = np.quantile(np.concatenate(statistics), [0.025 / 12, 1 - 0.025 / 12], axis=0)
    for j, name in enumerate(METHODS[:-1]):
        CI.append(
            [g, name, scores[j], scores[-1], 100 * (1 - scores[-1] / scores[j]), l[j], u[j]]
        )


def evaluate(samples, g, plans, args, dest):
    mats, u = samples.inputs(g, args.permutations, plans)
    with np.load(DATA / f"compare_{g}.npz") as obs:
        ref = obs["reference"]
        assert ref.shape == (64, 3)
        np.testing.assert_allclose(obs["direct_mu"][:, 2], u, rtol=1e-12)
        mean = np.empty((g, 7, 6, 3))
        var = np.empty_like(mean)
        mean[:, :3] = u[:, None, None]
        mean[:, 3:] = obs["conditional_mu"].transpose(0, 2, 1, 3)
        var[:, 3:] = obs["conditional_var"].transpose(0, 2, 1, 3)
    for j, (_, h) in enumerate(D):
        var[:, 0, j] = (1 / h - 1 / N) * mats[1][:, 0, 0, :]
    for j, k in enumerate(strata, 1):
        beta, plan = plans[k]
        var[:, j] = np.stack([conditional(a, beta, plan) for a in mats[k]])
        with np.load(DATA / f"nested_{g}.npz") as q:
            saved = q["conditional" + str(k)]
            np.testing.assert_allclose(saved, var[:, j], rtol=1e-10, atol=1e-23)
            LEDGER[f"{g}_K{k}_variance_max_abs_diff"] = float(abs(saved - var[:, j]).max())
            p = ref.mean(0)
            err = (
                ((q["actual_mean" + str(k)] - p) ** 2 + q["actual_var" + str(k)]) / p**2
            ).mean(0)
            for c, (n, h) in enumerate(D):
                for s, speed in enumerate(SPEEDS):
                    DIAGNOSTIC.append(
                        [
                            g,
                            k,
                            n,
                            h,
                            speed,
                            q["actual_mean" + str(k)][:, c, s].mean(),
                            100 * np.sqrt(err[c, s]),
                        ]
                    )
    assert var.min() > -1e-20 and np.isfinite(var).all()
    p = ref.mean(0)
    risk = (((mean - p) ** 2 + var) / p**2).mean(0)
    aggregate = 100 * np.sqrt(risk.reshape(7, 3, 2, 3).mean((1, 3)))
    LEDGER[f"{g}_count_minimum_split_192"] = int(np.sum(risk.argmin(0) == 6))
    for j, name in enumerate(METHODS):
        for c, (n, h) in enumerate(D):
            for s, speed in enumerate(SPEEDS):
                OUT.append(
                    [
                        g,
                        name,
                        n,
                        h,
                        speed,
                        p[s],
                        mean[:, j, c, s].mean(),
                        100 * np.sqrt(risk[j, c, s]),
                    ]
                )
        for b, h in enumerate((32, 64)):
            TALLY.append([g, name, h, aggregate[j, b]])
    if args.bootstrap:
        intervals(g, mean, var, ref)
    np.savez_compressed(
        dest / f"conditional_{g}.npz",
        mean=mean[:, :3],
        variance=var[:, :3],
        mom1=mats[1],
        mom8=mats[8],
    )
    print(g, "groups, RRMSE (%) by HF count and method")
    for j, name in enumerate(METHODS):
        print(name, aggregate[j].round(6))
    return ref


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, help="folder with sample-level arrays")
    ap.add_argument("--output", type=Path, default=ROOT / "results")
    ap.add_argument(
        "--bootstrap",
        action="store_true",
        help="50000 replicates for the 12 method comparisons",
    )
    ap.add_argument(
        "--permutations",
        action="store_true",
        help="verify 32 observed nested starts per group using original random streams (needs --inputs)",
    )
    args = ap.parse_args()
    if args.permutations and args.inputs is None:
        ap.error("--permutations needs --inputs")
    dest = args.output.resolve()
    if dest in (ROOT, TARGET, DATA):
        ap.error("use an output folder distinct from source folders")
    dest.mkdir(exist_ok=True, parents=True)
    LEDGER.update(
        route="individual" if args.inputs else "sufficient_statistics",
        bootstrap_replicates=50000 if args.bootstrap else 0,
        permutations_repeated=32 if args.permutations else 0,
        numpy=np.__version__,
        python=sys.version.split()[0],
    )
    finite_population_identity()
    sample = Samples(args.inputs)
    plans = fit(sample, dest)
    first = evaluate(sample, 512, plans, args, dest)
    second = evaluate(sample, 768, plans, args, dest)
    np.testing.assert_array_equal(first, second)
    x = np.load(DATA / "nested_512.npz")["hash_id"]
    y = np.load(DATA / "nested_768.npz")["hash_id"]
    assert len(set(x.tolist() + y.tolist())) == 1280
    write(
        dest / "Table7_detail.csv",
        [
            "groups",
            "method",
            "n",
            "h",
            "speed_m_s",
            "reference",
            "conditional_mean",
            "rrmse_pct",
        ],
        OUT,
    )
    write(dest / "Table7.csv", ["groups", "method", "hf_calls", "rrmse_pct"], TALLY)
    write(
        dest / "observed_starts.csv",
        ["groups", "strata", "n", "h", "speed_m_s", "mean", "rrmse_pct"],
        DIAGNOSTIC,
    )
    files = [("Table7_detail", 5), ("Table7", 3)]
    if args.bootstrap:
        write(
            dest / "Table7_paired.csv",
            [
                "groups",
                "other_method",
                "rrmse_other_pct",
                "rrmse_two_pct",
                "pooled_reduction_pct",
                "family_95lo",
                "family_95hi",
            ],
            CI,
        )
        files.append(("Table7_paired", 2))
    for name, width in files:
        check_csv(dest / (name + ".csv"), TARGET / (name + ".csv"), width)
    (dest / "audit.json").write_text(json.dumps(LEDGER, indent=2), encoding="utf-8")
    print("All comparisons with expected values passed.")


if __name__ == "__main__":
    main()
