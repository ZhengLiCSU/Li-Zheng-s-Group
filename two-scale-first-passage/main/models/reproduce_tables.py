"""Paired analysis of the three main experiments and the independent frame repeat."""

import argparse, csv, os
from itertools import product
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
NS = (2048, 4096, 8192)
HS = (32, 64)


def losses(name):
    with np.load(ROOT / "records" / (name + ".npz"), allow_pickle=False) as f:
        p = f["reference"]
        ref = p.mean(0)
        e = f["est"] / ref - 1.0
        observed = e * e
        if name == "analytical":
            a = f["parts"]
            t = np.repeat((a[..., 0] / ref - 1.0)[:, :, None, :], 2, axis=2)
            c = a[..., [1, 2]].transpose(0, 1, 3, 2) / ref**2
            h = a[..., 3][:, :, None, :] / ref**2
            bs, seed = 128, 6403249
        elif name == "duffing":

            def ordered(x):
                return x.transpose(0, 1, 3, 2, 4).reshape(len(x), 6, 2, 3)

            t = ordered(np.repeat((f["tbar"] / ref - 1.0)[:, :, :, None, :], 2, axis=3))
            e = ordered(e)
            observed = e * e
            z = f["s2"] / ref**2 * (1.0 / f["n"] - 1.0 / f["probes"])[..., None]
            c = ordered(np.repeat(z[:, :, :, None, :], 2, axis=3))
            h = ordered(f["H"] / ref**2)
            f_probe = ordered(
                np.repeat(
                    (f["s2"] / ref**2 / f["probes"][..., None])[:, :, :, None, :], 2, axis=3
                )
            )
            bs, seed = 250, 77238961
        else:
            t = f["full"] / ref - 1.0
            c = f["C"] / ref**2
            h = f["H"] / ref**2
            observed += f["ms"] / ref**2
            bs, seed = 500, 92972067
    stages = [t * t, c, np.broadcast_to(h, c.shape)]
    q = np.stack([sum(stages), observed], 1)
    if name == "duffing":
        # Full probe mean includes amplitude noise. Move this contribution out of
        # the direction term before reporting the two separate components.
        probe = f_probe
        stages[0] = stages[0] - probe
        stages[1] = stages[1] + probe
    assert q.shape[1:] == (2, 6, 2, 3) and np.isfinite(q).all() and q.min() >= 0
    return np.stack([t, e], 1), q, p, stages, bs, seed


def pool(q):
    # [G, mode, config, arm, limit] to [G, mode, category, arm]
    z = q.mean(-1)
    return np.concatenate(
        [
            z.mean(2, keepdims=True),
            z.reshape(len(z), 2, 3, 2, 2).mean(2),
            z,
            q.transpose(0, 1, 2, 4, 3).reshape(len(z), 2, 18, 2),
        ],
        axis=2,
    )


def gain(z):
    return 100.0 * (1.0 - np.sqrt(z[..., 1] / z[..., 0]))


def boot(t, q, p, bs, seed, R):
    G = len(t)
    n = len(p)
    rng = np.random.default_rng(seed)

    def avg(w, a):
        return (w @ a.reshape(G, -1)).reshape(len(w), *a.shape[1:])

    r0 = p / p.mean(0) - 1.0
    out = []
    for s in range(0, R, bs):
        m = min(bs, R - s)
        w = rng.multinomial(G, np.full(G, 1.0 / G), m) / G
        v = avg(w, q)
        if n > 1:
            ref = (rng.multinomial(n, np.full(n, 1.0 / n), m) @ r0 / n)[:, None, None, None, :]
            v = (v - 2.0 * ref * avg(w, t) + ref**2) / (1.0 + ref) ** 2
        out.append(gain(pool(v)))
    return np.concatenate(out)


def writecsv(f, rows):
    with f.open("w", encoding="utf-8-sig", newline="") as c:
        b = csv.DictWriter(c, fieldnames=rows[0])
        b.writeheader()
        b.writerows(rows)


def interval(b, j, i, k):
    d = {"family": k}
    if b is not None:
        d["sim95_lo"], d["sim95_hi"] = np.quantile(b[:, j, i], [0.025 / k, 1.0 - 0.025 / k])
    return d


def score(name, label, intervals, totals, detail, components):
    t, q, p, stages, bs, seed = losses(name)
    g = len(t)
    ref = p.mean(0)
    means = (1.0 + t[:, 1].mean(0)) * ref
    z = pool(q.mean(0, keepdims=True))[0]
    r = 100.0 * np.sqrt(z)
    reduction = gain(z)
    b = boot(t, q, p, bs, seed, 50000) if intervals else None
    extra = name == "frame_repeat"
    targets = [50, 45, 40] if name.startswith("frame") else [0.001, 0.0001, 0.00001]
    for j, metric in enumerate(("integrated", "observed")):
        keys = dict(model=label, groups=g, measure=metric)
        for i, h in enumerate(("all", 32, 64)):
            totals.append(
                dict(
                    **keys,
                    hf_calls=h,
                    single_pct=r[j, i, 0],
                    two_pct=r[j, i, 1],
                    gain_pct=reduction[j, i],
                    **interval(b, j, i, 12 if extra else (3 if i == 0 else 6)),
                )
            )
            if j == 0 and not extra:
                for stage, data in zip(("initial", "intermediate", "HF"), stages):
                    a = data if not i else data[:, i - 1 :: 2]
                    u, v = a.mean((0, 1, 3))
                    components.append(
                        dict(
                            model=label,
                            hf_calls=h,
                            stage=stage,
                            single_component_rrmse_pct=100 * np.sqrt(u),
                            two_component_rrmse_pct=100 * np.sqrt(v),
                            fraction_of_single_total_mse_saved_pct=100 * (u - v) / z[0, i, 0],
                        )
                    )
        for k, (n, h) in enumerate(product(NS, HS)):
            for m, target in enumerate(targets):
                i = 9 + 3 * k + m
                d = dict(**keys, candidates=n, hf_calls=h, target=target, reference=ref[m])
                for a, key in enumerate(("single_", "two_")):
                    d[key + "mean"] = means[k, a, m]
                    d[key + "bias_pct"] = 100 * (means[k, a, m] / ref[m] - 1)
                    d[key + "abs_rmse"] = ref[m] * r[j, i, a] / 100
                    d[key + "rrmse_pct"] = r[j, i, a]
                detail.append(
                    dict(
                        **d, gain_pct=reduction[j, i], **interval(b, j, i, 72 if extra else 54)
                    )
                )
    print(
        "%s (%d groups)  RRMSE %.9g%% -> %.9g%%   reduction %.6f%%"
        % (label, g, r[0, 0, 0], r[0, 0, 1], reduction[0, 0]),
        flush=True,
    )


def summary_table(totals):
    """Recreate Table 6 in the units and precision used by the manuscript."""
    with (ROOT / "records" / "Online_times.csv").open(encoding="utf-8-sig") as f:
        timings = list(csv.DictReader(f))
    output = []
    for r in totals:
        model = r["model"]
        if (
            r["measure"] != "integrated"
            or r["hf_calls"] == "all"
            or model.endswith("replicate")
        ):
            continue
        scale = 1e5 if model == "Analytical" else 1
        row = dict(
            model=model,
            hf=r["hf_calls"],
            single=f"{r['single_pct'] * scale:.4f}",
            two=f"{r['two_pct'] * scale:.4f}",
            gain_pct=f"{r['gain_pct']:.2f}",
        )
        if "sim95_lo" in r:
            row["lower"] = f"{r['sim95_lo']:.2f}"
            row["upper"] = f"{r['sim95_hi']:.2f}"
        digits = {"Analytical": 4, "Duffing": 2, "Frame": 1}[model]
        for arm in ("single", "two"):
            times = [
                float(t["seconds"])
                for t in timings
                if t["model"] == model and t["h"] == str(r["hf_calls"]) and t["method"] == arm
            ]
            assert len(times) == 3
            row[arm + "_min_s"] = f"{min(times):.{digits}f}"
            row[arm + "_max_s"] = f"{max(times):.{digits}f}"
        output.append(row)
    return output


def aggregate_frame():
    rows = {}
    with (ROOT / "records" / "Table7_detail.csv").open(encoding="utf-8-sig") as stream:
        for a in csv.DictReader(stream):
            key = (a["groups"], a["method"], a["h"])
            rows.setdefault(key, []).append(float(a["rrmse_pct"]))
    assert len(rows) == 28 and all(len(v) == 9 for v in rows.values())
    return [
        dict(groups=g, method=m, hf_calls=h, rrmse_pct=np.sqrt(np.mean(np.square(v))))
        for (g, m, h), v in rows.items()
    ]


def check(name, rows):
    with (ROOT / "expected" / name).open(encoding="utf-8-sig") as stream:
        expected = list(csv.DictReader(stream))
    assert len(expected) == len(rows)
    for i, (new, old) in enumerate(zip(rows, expected)):
        for k, v in new.items():
            if str(v) == old[k]:
                continue
            if not np.isclose(
                float(v),
                float(old[k]),
                rtol=1e-8,
                atol=1e-9 if k.endswith("_pct") or k.startswith("sim") else 1e-16,
            ):
                raise ValueError((name, i, k, v, old[k]))
    print("Verified", name, len(rows), "rows")


def reference_table():
    """Pooled RRMSE reductions for each frame reference, including the cross-group check."""
    ref = np.load(ROOT / "records/frame_references.npz")
    names = [
        "Independent, with controls",
        "Same histories, no controls",
        "Separate direct HF IS",
        "Direct HF IS on evaluation inputs",
        "Distinct-group products",
    ]
    rows = [dict(reference=name) for name in names]
    for tag, raw in [("frame", "primary"), ("frame_repeat", "repeat")]:
        with np.load(ROOT / "records" / (tag + ".npz")) as f:
            m = f["full"]
            v = f["C"] + f["H"]
            d = ref[raw]
            size = len(m)
            assert d.shape == (size, 3)
            for j, p in enumerate(
                [
                    f["reference"].mean(0),
                    ref["uncontrolled"].mean(0),
                    ref["separate"].mean(0),
                    d.mean(0),
                    d.mean(0),
                ]
            ):
                loss = ((m - p) ** 2 + v).mean(0) / p**2
                if j == 4:
                    # Remove same-group products with a shared direct reference.
                    z = (d - d.mean(0))[:, None, None, :]
                    loss += ((2 * (m - m.mean(0)) - z) * z).mean(0) / (p**2 * (size - 1))
                rows[j]["groups_" + str(size)] = float(gain(loss.mean((0, 2))))
    return rows


def case_table(rows, model):
    scales = {"Analytical": None, "Duffing": [1e3, 1e5, 1e6], "Frame": [1e3, 1e4, 1e5]}
    result = []
    for n, h in product(NS, HS):
        a = [
            r
            for r in rows
            if r["measure"] == "integrated"
            and r["model"] == model
            and r["candidates"] == n
            and r["hf_calls"] == h
        ]
        assert len(a) == 3
        line = dict(candidates=n, hf=h)
        for j, r in enumerate(a):
            if model == "Analytical":
                line["mean_deviation_" + str(j + 1)] = (
                    f"{1e7 * r['two_bias_pct']:+.2f}".replace("-0.00", "+0.00")
                )
            else:
                line["mean_" + str(j + 1)] = f"{scales[model][j] * r['two_mean']:.5f}"
        for arm in ("single", "two"):
            for j, r in enumerate(a):
                x = r[arm + "_rrmse_pct"]
                line[arm + "_" + str(j + 1)] = (
                    f"{1e5 * x:.3f}" if model == "Analytical" else f"{x:.4f}"
                )
        result.append(line)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--intervals", action="store_true", help="50000 paired bootstrap replicates per model"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "tables")
    args = parser.parse_args()
    out = args.output.resolve()
    if out in [ROOT / "records", ROOT / "expected"]:
        parser.error("Select a separate output directory")
    out.mkdir(parents=True, exist_ok=True)
    totals, detail, components = [], [], []
    for name, label in [
        ("analytical", "Analytical"),
        ("duffing", "Duffing"),
        ("frame", "Frame"),
        ("frame_repeat", "Frame replicate"),
    ]:
        score(name, label, args.intervals, totals, detail, components)
    for j, label in enumerate(("Analytical", "Duffing", "Frame"), 2):
        writecsv(out / f"Table{j}.csv", case_table(detail, label))
    writecsv(out / "Table5.csv", reference_table())
    writecsv(out / "Table6.csv", summary_table(totals))
    writecsv(out / "Table7.csv", aggregate_frame())
    for name, rows in [
        ("Model_totals.csv", totals),
        ("All_comparisons.csv", detail),
        ("Stage_contributions.csv", components),
    ]:
        writecsv(out / name, rows)
        check(name, rows)


if __name__ == "__main__":
    main()
