import sys, os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, json

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import check_reference as c


def stats():
    grids = []
    vals = None
    for n in [641, 1281, 2561, 5121]:
        T = np.linspace(0, 8, n)
        c.L = np.sin(np.pi * T / 16)
        c.Q = 0.65 * np.sin(np.pi * T / 8)
        c.Q[-1] = 0.0
        x = np.array(
            [
                [c.integrate(j, cond, order) for j in range(3)]
                for cond in ["x", "y"]
                for order in [20, 48]
            ]
        )
        if vals is None:
            vals = x[-1]
        grids.append(
            dict(
                n=n,
                prob=x[-1].tolist(),
                difference_pct=((x[-1] / vals - 1) * 100).tolist(),
                quadrature_max=float(abs(x / x[-1] - 1).max()),
            )
        )
    out = {"grids": grids}
    d = np.load(root / "records/duffing.npz")
    ref = d["reference"]
    mu = ref.mean(axis=0)
    out["Duffing"] = {
        "reference": mu.tolist(),
        "se": (ref.std(0, ddof=1) / len(ref) ** 0.5).tolist(),
    }
    for j, k in enumerate(["preset", "selective"]):
        err = abs(d["est"][:, :, j, :, :] / mu - 1) * 100
        out["Duffing"][k] = {
            "max": float(err.max()),
            "over10": int((err > 10).sum()),
            "n": err.size,
            "abs_quantiles": np.quantile(err, [0.95, 0.99, 0.999]).tolist(),
            "max_by_cell": err.max(0).tolist(),
            "q99_by_cell": np.quantile(err, 0.99, axis=0).tolist(),
        }
    for name in ["frame", "frame_repeat"]:
        x = np.load(root / f"records/{name}.npz")
        r = x["reference"].mean(0)
        V = np.mean(((x["full"] - r) ** 2 + x["H"] + x["C"]) / r**2, (0, 1, 3))
        h = float(np.mean(x["H"] / r**2))
        out[name] = dict(
            rmse=(100 * np.sqrt(V)).tolist(),
            gain=float(100 * (1 - (V[1] / V[0]) ** 0.5)),
            cap=float(100 * (1 - (1 - h / V[0]) ** 0.5)),
            stage=100 * h**0.5,
        )
    return out


if __name__ == "__main__":
    out = stats()
    Path("tests.json").write_text(json.dumps(out, indent=2))
    print(out["grids"])
    print(out["frame"], out["frame_repeat"])
    for k in ["preset", "selective"]:
        print(k, str(out["Duffing"][k])[:151])
