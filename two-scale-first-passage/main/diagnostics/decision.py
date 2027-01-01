"""Conditional variance bound versus a single two-scale draw. Does not read any reference probability."""

import sys, os, json
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

root = Path(sys.argv[1]).resolve()


def get(s):
    f = np.load(root / "records" / ("frame" + s + ".npz"))
    return f["first"], f["full"], f["sha256"]


def calc(X, scale):
    y = X / scale
    return np.mean(y.var(axis=0, ddof=1), axis=-1)


a, c, id0 = get("")
b, d, id1 = get("_repeat")
assert len(set(id0).union(set(id1))) == 1280
# Use only the first 32 harmonic-only group outputs for the 2048/32 setting to scale all target probabilities.
scale = a[:32, 0, 0].mean(0)
assert np.all(scale > 0)


def score(first, conditioned, scale):
    # compare one-start two-scale to conditioned harmonic and to one-start harmonic
    x = np.stack([first[:, :, 0], first[:, :, 1], conditioned[:, :, 0]], axis=2)
    v = calc(x, scale)
    return np.r_[v.mean(0, keepdims=True), v]


def gain(v):
    return 100 * (1 - np.sqrt(v[..., 1:2] / v[..., [0, 2]]))


def boot(first, conditioned, scale, seed):
    n = len(first)
    rng = np.random.default_rng(seed)
    samples = []
    x = np.stack([first[:, :, 0], first[:, :, 1], conditioned[:, :, 0]], axis=2) / scale
    x -= x.mean(0)
    X = x.reshape(n, -1)
    X = np.c_[X, X**2]
    for i in range(100):
        w = rng.multinomial(n, np.full(n, 1.0 / n), 500) / n
        means, ms = np.split(w @ X, 2, axis=1)
        v = (ms - means**2).reshape(-1, 6, 3, 3).mean(-1)
        samples.append(gain(np.concatenate([v.mean(1, keepdims=True), v], axis=1)))
    return np.concatenate(samples)


out = {
    "pilot_scale": scale.tolist(),
    "columns": ["one_start_harmonic", "all_input_harmonic"],
    "setting": ["pooled", "2048+32", "2048+64", "4096+32", "4096+64", "8192+32", "8192+64"],
}
for j, (k, p, q) in enumerate([("development_replay", a[32:], c[32:]), ("replication", b, d)]):
    vs = score(p, q, scale)
    g = gain(vs)
    r = boot(p, q, scale, 452131 + j)
    sens = []
    for i in range(3):
        for s in [0.5, 2]:
            ss = scale.copy()
            ss[i] *= s
            sens.append(gain(score(p, q, ss)))
    limits = np.quantile(r, [0.025 / 14, 1 - 0.025 / 14], axis=0)
    out[k] = dict(
        gain=g.tolist(),
        variance=vs.tolist(),
        interval_14=limits.tolist(),
        scale_changes=np.array(sens).tolist(),
    )
    print(
        k,
        g.round(3),
        limits[:, 0:2].round(3),
        np.min(sens, 0)[0],
        np.max(sens, 0)[0],
        limits[0].min(),
    )
print(scale)
Path("allocation.json").write_text(json.dumps(out, indent=2))
