"""Paired precision comparison. Accumulated means and variances only. No scoring reference needed."""

from pathlib import Path
import numpy as np, json, csv

D = dict(np.load("design.npz"))
s = D["s"]
bud = dict(np.load("budget.npz"))
k = int(bud["k"])
b = bud["b"]
H, N = bud["H"], bud["N"]
u = []
g = []
f = []
v = []
ids = []
for j in range(128):
    with np.load(f"heldout/g{j:03}.npz") as a:
        u.append(a["est"][0])
        f.append(a["full"])
        y, c, x = a["m" + str(k)]
        r = y - 2 * b * c + b * b * x
        v.append(
            ((1 / H - 1 / N)[:, None] * r + (1 / N - k / 16384)[:, None] * y).sum(0) / k**2
        )
        if j < 64:
            g.append(a["est"])
            ids.append(a["ids"])
u = np.array(u)
g = np.array(g)
v = np.array(v)
f = np.array(f)
ids = np.array(ids)
assert np.isfinite(u).all() and np.min(v) >= 0.0
np.savez("test_stats.npz", est=u, stress=g, mfConditional=v, mfMean=f, selected=ids)
y = np.concatenate([u, f[:, None]], 1) / s
a = y - y.mean(0)


def measure(q):
    t = len(y)
    z = ((q @ (a * a).reshape(t, -1)) - (q @ a.reshape(t, -1)) ** 2) * t / (t - 1)
    z = z.reshape(-1, 4, 3)
    z[:, 3] += q @ (v / s**2)
    return 100 * np.sqrt(np.concatenate([z, z.mean(2, keepdims=True)], axis=2))


pt = measure(np.full((1, len(y)), 1 / len(y)))[0]
rng = np.random.default_rng(23658073)
V = np.concatenate(
    [
        measure(rng.multinomial(len(y), np.full(len(y), 1 / len(y)), 500) / len(y))
        for _ in range(50)
    ]
)
red = 100 * (1 - pt[2] / pt[1])
ci = np.percentile(100 * (1 - V[:, 2] / V[:, 1]), [2.5, 97.5], axis=0)
stress = 100 * (g / s).std(axis=0, ddof=1)
allrisk = np.sqrt((stress**2).mean(2))
gains = 100 * (1 - allrisk[:, 2] / allrisk[:, 1])
print(
    "pilot",
    s,
    "means",
    y.mean(0) * s,
    "scaled sd, total",
    pt,
    "reduction, intervals",
    red,
    ci,
    "selection changes",
    gains,
    flush=True,
)
A = np.concatenate([u, f[:, None]], 1)
np.savetxt(
    "precision.csv",
    np.c_[A.mean(0), pt],
    delimiter=",",
    header="mean47.5,mean42.5,mean37.5,sd47.5,sd42.5,sd37.5,sdTotal",
)
np.savetxt(
    "variation.csv",
    np.c_[stress[:, 1], stress[:, 2], allrisk[:, 1:], gains],
    delimiter=",",
    header="harm47.5,harm42.5,harm37.5,split47.5,split42.5,split37.5,harm,split,reduction",
)
np.savetxt(
    "gains.csv",
    np.vstack([red, ci]),
    delimiter=",",
    header="gain47.5,gain42.5,gain37.5,gainTotal",
)
print(
    "diff from base HF sets",
    [np.mean([len(set(i[0]) - set(i[k])) for i in ids]) for k in range(8)],
)
