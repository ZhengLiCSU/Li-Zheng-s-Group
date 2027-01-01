from pathlib import Path
import numpy as np, sys, json

f = [np.load(f"stress/s{i:04d}.npz") for i in range(64)]
ref = np.load(Path(sys.argv[1]) / "records/duffing.npz")["reference"].mean(0)
v = np.stack([x["results"] for x in f])
z = np.stack([x["full"] for x in f])
hf = np.mean(v[:, :, :, :3] / ref**2, axis=0)
q = np.mean(((z / ref - 1) ** 2), axis=0)[None, None, :] + hf
per = 100 * np.sqrt(q)
total = 100 * np.sqrt(q.mean((0, 2)))
H = 100 * np.sqrt(hf.mean((0, 2)))
out = dict(
    arms=[
        "standard",
        "permutation16",
        "floor1",
        "floor6",
        "0.5a",
        "2a",
        "0.5b",
        "2b",
        "0.5c",
        "2c",
    ],
    total=total.tolist(),
    hf=H.tolist(),
    cell=per.tolist(),
    mean_abs_mass_shift=(v[:, :, :, 3].mean((0, 1))).tolist(),
)
print("hf", H, "overall", total, "sum_changes", v[:, :, :, 3].mean((0, 1)))
print("by target", np.sqrt(q.mean(0)).T * 100)
Path("sensitivity.json").write_text(json.dumps(out, indent=1))
np.savez_compressed("conditional_risks.npz", v=v, z=z)
