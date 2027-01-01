"""Verify selected histories and reproduce all crossed building comparisons.
Run with Python 3.13 and NumPy. No structural solver or external downloads are required.
All comparisons use intact independent groups. Evaluation groups and direct nonlinear reference groups use separate seeds.
"""

from pathlib import Path
from robust import matched
import os, csv, json, hashlib

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
CASES = [(45, 1), (45, 3), (30, 1), (30, 3)]
H = (32, 64)
SPEED = (50, 45, 40)
ORDER = ["common", "environment", "harmonic", "split"]
M = 4096
N = 192
F = 64
R = 1024
B = 50000


def read(path):
    with np.load(path, allow_pickle=False) as v:
        return dict(v)


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        c = csv.DictWriter(f, list(rows[0]))
        c.writeheader()
        c.writerows(rows)


def bounds(value, comparisons=1):
    alpha = 0.025 / comparisons
    return np.quantile(value, [alpha, 1.0 - alpha], axis=0)


def draw_counts(ngroup, rng):
    ids = rng.integers(0, ngroup, (B, ngroup))
    return (
        np.bincount((ids + np.arange(B)[:, None] * ngroup).ravel(), minlength=B * ngroup)
        .reshape(B, ngroup)
        .astype(float)
    )


def mean_se(q):
    return q.mean(0), q.std(0, ddof=1) / np.sqrt(len(q))


def boot_var(P, count):
    # Center before squaring to avoid loss of precision for nearly constant probabilities.
    z = P - P.mean(0, keepdims=True)
    dims = z.shape[1:]
    n = len(P)
    A = z.reshape(n, -1)
    return np.maximum(0.0, ((count @ (A * A)) - (count @ A) ** 2 / n) / (n - 1)).reshape(
        (len(count),) + dims
    )


def verify(root, n, r, g, ref, fit):
    m = json.loads((root / "design.json").read_text())
    assert [n, r, N, M, F, R] == [
        m[k]
        for k in [
            "structure",
            "rank",
            "n_evaluation",
            "screen",
            "n_reference",
            "n_direct_per_group",
        ]
    ]
    assert m["candidate"] == 2048 and m["pilots"] == 6 and m["budgets"] == [32, 64]
    assert len(set(m["streams"].values())) == len(m["streams"])
    assert list(fit["arms"]) == ORDER
    assert np.all(np.isfinite(g["p"])) and g["p"].shape == (N, 2, 4, 3)
    assert len(set(g["screen_hash"])) == N and np.all(g["rho_min"] >= 0.01 - 1e-12)
    assert ref["peak"].shape == (F, R, 2) and ref["w"].shape == (F, R, 3)
    assert np.all((ref["w"] > 0) & (ref["w"] <= 3.0 / 0.065 + 1.0e-10))
    dg = hashlib.sha256()
    for name in ["environment", "calibration", "signed", "fit", "cos", "gauss"]:
        files = read(root / (name + ".npz"))
        for k in sorted(files):
            dg.update(files[k].tobytes())
    assert dg.hexdigest() == m["digest"]
    assert np.array_equal(g["id32"][:, :6], g["id64"][:, :6])
    assert np.min(fit["scale"]) > 0
    assert str(fit["selected"]) == ORDER[1 + np.argmin(fit["score"][1:3, 0])]
    np.testing.assert_allclose(fit["score"][:, 0], fit["score"][:, 3:].min(1))
    for a, (left, right) in enumerate(((0, 0), (384, 0), (0, 384), (192, 192))):
        beta = fit["coef"][:, a, :]
        assert np.count_nonzero(beta[267 + left : 651]) == 0
        assert np.count_nonzero(beta[651 + right :]) == 0
        assert np.count_nonzero(beta[:267]) > 0
    for b, h in enumerate(H):
        J, p, q, u, Y = (g[t + str(h)] for t in ("id", "rho", "pi", "phat", "obs"))
        assert (
            J.shape == (N, h)
            and np.all(J < M)
            and np.min(np.diff(np.sort(J.astype(int)), axis=1)) > 0
        )
        assert np.all((p >= 0.01 - 1.0e-12) & (p <= 1.0)) and np.all((u >= 0) & (u <= 1))
        assert (
            np.all(q[:, :6] == 1.0)
            and np.min(q[:, 6:]) >= 0.02 * (h - 6) / (2048.0 - 6) - 1.0e-12
        )
        assert np.all((q > 0.0) & (q <= 1.0))
        y = (Y[:, :, :2].max(2) >= 1.0).astype(float)
        assert np.all(y == (Y[:, :, 2:].min(2) <= 400))
        assert np.array_equal(y[:, :6], u[:, :6])
        term = (((y - u) / (p * q))[:, :, None] * g["w" + str(h)]).sum(1) / M
        np.testing.assert_allclose(term, g["corr"][:, b], atol=1.0e-15, rtol=1.0e-12)
        restored = (g["initial"] + g["mid"] + term)[:, None, :] - g["adjust"]
        np.testing.assert_allclose(restored, g["p"][:, b], atol=1.0e-15, rtol=1.0e-12)
    if (n, r) == (45, 3):
        assert np.array_equal(ref["first"].min(-1) <= 400, ref["peak"].max(-1) >= 1.0)
        np.testing.assert_allclose(g["aux"][:, :, 2], g["p"][:, :, 3], atol=1.0e-15)
        np.testing.assert_allclose(
            g["aux"][:, :, 3] + g["aux"][:, :, 4], g["aux"][:, :, 2], atol=1.0e-15
        )


def direct(ref):
    return ((ref["peak"].max(-1) >= 1.0)[:, :, None] * ref["w"]).mean(1)


def engineering(g, ref, wb, db, table):
    t0, t1 = ref["first"].transpose(2, 0, 1)
    t = np.minimum(t0, t1)
    tie = ((t <= 400) & (t0 == t1)).sum()
    answers = np.stack(
        [t <= 200, t <= 300, t <= 400, (t <= 400) & (t0 <= t1), (t <= 400) & (t1 < t0)], 2
    ).astype(float)
    obs = np.einsum("rsi,rsj->rij", answers, ref["w"]) / R
    raw = g["aux"]
    dm, dse = mean_se(obs)
    sm, sse = mean_se(raw)
    D = (db @ obs.reshape(F, -1) / F).reshape(-1, 5, 3)
    P = (wb @ raw.reshape(N, -1) / N).reshape(-1, 2, 5, 3)
    diff = 100 * (P / D[:, None] - 1)
    lo, hi = bounds(diff, 30)
    for b, h in enumerate(H):
        for k, label in enumerate(
            ["10s", "15s", "20s", "roof_first_including_ties", "drift_first"]
        ):
            for i, sp in enumerate(SPEED):
                row = dict(
                    hf=h,
                    target=label,
                    speed=sp,
                    estimate=sm[b, k, i],
                    group_sd=sse[b, k, i] * np.sqrt(N),
                    se=sse[b, k, i],
                    direct=dm[k, i],
                    direct_se=dse[k, i],
                    relative_difference_pct=100 * (sm[b, k, i] / dm[k, i] - 1),
                    low_pct=lo[b, k, i],
                    high_pct=hi[b, k, i],
                    negative_count=int((raw[:, b, k, i] < 0.0).sum()),
                    below_previous=int((raw[:, b, k, i] < raw[:, b, k - 1, i]).sum())
                    if k in (1, 2)
                    else "",
                    evaluations=N,
                    fraction_pct=100 * sm[b, k, i] / sm[b, 2, i],
                    direct_fraction_pct=100 * dm[k, i] / dm[2, i],
                    ties_in_reference=int(tie),
                )
                table.append(row)
    increases = (np.diff(raw[:, :, :3, :], axis=2) < 0.0).any(axis=2)
    neg = (raw[:, :, :3, :] < 0.0).any(axis=2)
    return {
        "checks": int(neg.size),
        "negative_cdf": int(neg.sum()),
        "nonmonotone": int(increases.sum()),
        "ties_direct": int(tie),
        "negative_modes": int((raw[:, :, 3:, :] < 0.0).sum()),
        "mode_records": int(raw[:, :, 3:, :].size),
        "min_cdf": float(raw[:, :, :3].min()),
        "min_mode": float(raw[:, :, 3:].min()),
        "max_abs_percentage_point_difference": float(
            np.abs(100 * (sm[:, 3, :] / sm[:, 2, :] - dm[3, :] / dm[2, :])).max()
        ),
    }


def summarize(path, folder):
    summary = []
    detail = []
    secondary = []
    errors = []
    diagnostics = []
    aux = {}
    checks = []
    for n, r in CASES:
        cell = path / f"S{n}R{r}"
        g = read(cell / "groups.npz")
        ref = read(cell / "reference.npz")
        fit = read(cell / "fit.npz")
        verify(cell, n, r, g, ref, fit)
        y = g["p"]
        s = fit["scale"]
        chosen = str(fit["selected"])
        k = ORDER.index(chosen)
        checks.extend(matched(y, s, g["adjust"], k, ref, (n, r), H, SPEED))
        print("Verified", n, r, chosen, "scale", s, flush=True)
        rng = np.random.default_rng([4692111, n, r])
        wb = draw_counts(N, rng)
        db = draw_counts(F, rng)
        D = direct(ref)
        mD, seD = mean_se(D)
        p, se = mean_se(y)
        Q = 100 * y / s
        # k indexes the better single-scale extension on the separate validation groups.
        var = Q.var(0, ddof=1)
        bv = boot_var(Q, wb)
        pov = y[:, :, 3, :]
        bootmean = (wb @ pov.reshape(N, -1) / N).reshape(-1, 2, 3)
        bootref = db @ D / F
        Rdiff = 100 * (bootmean / bootref[:, None, :] - 1.0)
        dl, du = bounds(Rdiff, 24)
        actual = 100 * (p[:, 3] / mD - 1.0)
        drms = 100 * np.sqrt(np.mean((pov / mD - 1.0) ** 2, axis=0))
        for budget, idx in (("pooled", [0, 1]), ("32", [0]), ("64", [1])):
            A = np.sqrt(var[idx].mean((0, 2)))
            Z = np.sqrt(bv[:, idx].mean((1, 3)))
            row = dict(stories=n, spatial_rank=r, budget=budget, selected=chosen)
            for j, b in enumerate(ORDER):
                row[b + "_pct"] = A[j]
            for j, b in ((1, "env"), (2, "harm"), (k, "selected")):
                gain = 100 * (1.0 - A[3] / A[j])
                lv, hv = bounds(
                    100 * (1.0 - Z[:, 3] / Z[:, j]),
                    (4 if budget == "pooled" else 8) * (1 if b == "selected" else 2),
                )
                row.update({b + "_gain_pct": gain, b + "_low_pct": lv, b + "_high_pct": hv})
            row["largest_abs_direct_gap_pct"] = np.max(np.abs(actual[idx]))
            row["largest_direct_se_pct"] = np.max(100 * seD / mD)
            row["gap_intervals_excluding_zero"] = int(((dl[idx] > 0) | (du[idx] < 0)).sum())
            row["independent_groups"] = N
            summary.append(row)
            if budget == "pooled":
                print(
                    "  SDs and gain interval",
                    np.round(A, 6),
                    np.round([gain, lv, hv], 4),
                    "direct gap",
                    np.round(actual, 4),
                    flush=True,
                )
        if (n, r) == (45, 3):
            aux = engineering(g, ref, wb, db, secondary)
        for b, h in enumerate(H):
            for i, speed in enumerate(SPEED):
                row = dict(
                    stories=n,
                    spatial_rank=r,
                    hf=h,
                    speed=speed,
                    reference_mean=mD[i],
                    reference_se=seD[i],
                    scale=s[i],
                    single=chosen,
                    relative_gap_pct=actual[b, i],
                    gap_low_pct=dl[b, i],
                    gap_high_pct=du[b, i],
                    rms_discrepancy_pct=drms[b, i],
                )
                for j, label in enumerate(ORDER):
                    err = y[:, b, j, i] - mD[i]
                    row[label + "_mean"] = p[b, j, i]
                    row[label + "_sd"] = se[b, j, i] * np.sqrt(N)
                    row[label + "_scaled_sd_pct"] = np.sqrt(var[b, j, i])
                    row[label + "_rmse_vs_finite_reference"] = np.sqrt(np.mean(err**2))
                    row[label + "_rrmse_vs_finite_reference_pct"] = (
                        np.sqrt(np.mean(err**2)) * 100 / mD[i]
                    )
                row["gain_pct"] = 100 * (1 - np.sqrt(var[b, 3, i] / var[b, k, i]))
                il, iu = bounds(100 * (1 - np.sqrt(bv[:, b, 3, i] / bv[:, b, k, i])), 24)
                row.update(gain_low_pct=il, gain_high_pct=iu)
                detail.append(row)
        mis = read(cell / "netcheck.npz")
        for label, obs in zip(("LF", "LF_NN"), mis["summary"]):
            errors.append(
                dict(
                    stories=n,
                    spatial_rank=r,
                    model=label,
                    relative_displacement_error_pct=obs[0],
                    peak_limit_rmse_pct=obs[1],
                    classification_error_pct=obs[2],
                    histories=400,
                )
            )
        diagnostics.append(
            dict(
                stories=n,
                spatial_rank=r,
                mean_screen_s=g["seconds"][:, 0].mean(),
                mean_candidate_s=g["seconds"][:, 3].mean(),
                mean_auxiliary=g["auxiliary"].mean(),
                min_rho=g["rho_min"].min(),
                min_pi32=g["floor32"].min(),
                min_pi64=g["floor64"].min(),
                online_distinct_hf=int((g["hf_times"][:, :, 1].sum(1) + 6).sum()),
                pilot_count_per_group=6,
                ref_hf=R * F,
                ref_s_per_hf=ref["seconds"][:, 1].sum() / (R * F),
                mean_extrapolated=g["extrapolated"].mean(),
                env_score=fit["score"][1, 0],
                harm_score=fit["score"][2, 0],
                split_score=fit["score"][3, 0],
            )
        )
    folder.mkdir(parents=True, exist_ok=True)
    for f, rows in [
        ("precision", summary),
        ("probabilities", detail),
        ("engineering", secondary),
        ("histories", errors),
        ("diagnostics", diagnostics),
        ("robustness", checks),
    ]:
        assert all(
            np.isfinite(v)
            for row in rows
            for v in row.values()
            if isinstance(v, (float, np.floating))
        )
        write(folder / (f + ".csv"), rows)
    (folder / "engineering.json").write_text(json.dumps(aux, indent=2) + "\n")
    print("Crossed comparisons complete. Results:", folder)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O for numerical checks.")
    summarize(ROOT / "records", ROOT / "tables")
