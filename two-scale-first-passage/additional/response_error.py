"""Population summaries for the complete set of active time histories. NumPy only."""

from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np, csv

base = Path(__file__).resolve().parent
r = base / "results"
names = ["65_linear", "257_linear", "129_common", "65_common"]
labels = ["displacement", "velocity", "both"]


def compute():
    D = np.load(r / "response_data.npz")
    G = np.load(r / "groups.npz")
    x = D["values"]
    z = D["peaks"]
    n = D["totals"]
    assert np.array_equal(D["group"], np.arange(512)) and x.shape == (512, 3, 4, 3, 10)
    assert np.array_equal(n, G["gate"]) and np.all(x[..., 0] == n[:, :, None, None])
    np.testing.assert_allclose(z[:, :, 1:3], G["sqerr"][:, :, :2], rtol=2.0e-9, atol=1.0e-9)
    np.testing.assert_allclose(
        x[:, :, :, 2, 1:4], x[:, :, :, 0, 1:4] + x[:, :, :, 1, 1:4], rtol=1.0e-10
    )
    np.testing.assert_allclose(
        x[..., 2] - x[..., 3], 2 * x[..., 8] - x[..., 9], rtol=1.0e-9, atol=1.0e-9
    )

    def stats(s):
        a = np.moveaxis(s, -1, 0)
        return np.stack(
            [
                100 * np.sqrt(a[2] / a[1]),
                100 * np.sqrt(a[3] / a[1]),
                100 * (1 - np.sqrt(a[3] / a[2])),
                100 * a[4] / a[0],
                100 * a[7] / a[0],
                100 * a[5] / a[0],
                100 * a[6] / a[0],
            ],
            -1,
        )

    ag = stats(x.sum((0, 1)))
    tbl = []
    rng = np.random.default_rng(20261229241)
    boot = []
    for _ in range(100):
        b = rng.multinomial(512, np.full(512, 1 / 512), 500)
        v = (b @ x.sum(1).reshape(512, -1)).reshape(500, 4, 3, 10)
        boot.append(stats(v))
    lo, hi, slo, shi = np.quantile(
        np.concatenate(boot), [0.025, 0.975, 0.025 / 12, 1 - 0.025 / 12], axis=0
    )
    for j, k in enumerate(names):
        for c, lab in enumerate(labels):
            rec = dict(
                grid=k,
                component=lab,
                histories=int(n.sum()),
                num_closer=int(x[:, :, j, c, 4].sum()),
            )
            for m, key in enumerate(
                [
                    "LF_pct",
                    "NN_pct",
                    "relative_gain_pct",
                    "closer_pct",
                    "both_components_closer_pct",
                    "mean_history_LF_pct",
                    "mean_history_NN_pct",
                ]
            ):
                rec.update(
                    {key: ag[j, c, m], key + "_lo": lo[j, c, m], key + "_hi": hi[j, c, m]}
                )
            rec["sim_gain_lo"] = slo[j, c, 2]
            rec["sim_gain_hi"] = shi[j, c, 2]
            for i, size in enumerate([2048, 4096, 8192]):
                rec["gain_n%d" % size] = stats(x[:, i, j, c].sum(0))[2]
            tbl.append(rec)
            print(k, lab, " ".join("%.5f" % v for v in ag[j, c]), flush=True)
    with (r / "histories.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tbl[0].keys())
        w.writeheader()
        w.writerows(tbl)
    print(
        "counts",
        n.sum(0),
        "peak win share",
        z[:, :, 3].sum() / n.sum(),
        "Torch peak max abs",
        D["maxdiff"].max(),
    )


if __name__ == "__main__":
    compute()
