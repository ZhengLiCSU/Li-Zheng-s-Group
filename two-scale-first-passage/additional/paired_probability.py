"""Group-paired resampling with an independently resampled, finite reference. Only NumPy is required."""

from pathlib import Path
import os, sys, json, csv

for key in ["MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np

root = Path(__file__).resolve().parent
out = root / "results"
B = 50000
seed = 20261229178
ns = (2048, 4096, 8192)
hs = (32, 64)
targets = ("1e-3", "1e-4", "1e-5")
names = ["NN", "LF_at_NN"]
pairs = [(1, 0)]
tags = ["locked_NN"]
ref = np.load(out / "groups.npz")
R = ref["reference"]
p = R.mean(0)
G = len(ref["group"])
assert R.shape == (256, 3) and G == 512
assert np.array_equal(ref["group"], np.arange(G))
assert np.unique(ref["digest"]).size == 3 * G


def save(name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def delta(x, y):
    return 100.0 * (x - y) / (x + np.sqrt(x * y))


def q(x, c=1):
    return np.quantile(x, [0.025 / c, 1 - 0.025 / c], axis=0)


def matrix(a):
    return a.transpose(0, 2, 1, 3, 4).reshape(G, -1, 18)


def expand(a):
    return np.repeat(a[:, :, None, :], 2, axis=2).reshape(G, 18)


P = np.tile(p, 6)
t = expand(ref["tbar"]) - P
err = matrix(ref["est"]) - P
H = matrix(ref["H"])
s = expand(ref["s2"])
d = s / np.repeat(ns, 6)
a = t * t - s / 8192.0
common = a + d
risk = common[:, None, :] + H
obs = err**2
assert (risk >= 0).all()
labels = [(n, h, k) for n in ns for h in hs for k in targets]
regions = (
    [("all", "all", "all", np.arange(18))]
    + [
        (n, h, "all", np.arange(3 * j, 3 * j + 3))
        for j, (n, h) in enumerate([(n, h) for n in ns for h in hs])
    ]
    + [("all", "all", k, np.arange(i, 18, 3)) for i, k in enumerate(targets)]
    + [("all", h, "all", np.where(np.array([b == h for _, b, _ in labels]))[0]) for h in hs]
)
print("groups", G, "bootstrap", B, flush=True)
gen = np.random.default_rng(seed)
# Compute group means in batches. For any resampled reference shift u, E[(x-u)^2]=E[x^2]-2uE[x]+u^2.
# Keep the two arms paired for all 18 target-by-design combinations.
library = [t, common, H, err, obs]
flat = np.concatenate([x.reshape(G, -1) for x in library], axis=1)
sizes = np.cumsum([x.size // G for x in library])
L, N = np.array(pairs).T
acg = []
acobs = []
armmeans = []
refb = []
for j in range(0, B, 250):
    m = min(250, B - j)
    w = gen.multinomial(G, np.full(G, 1.0 / G), size=m) / G
    r = gen.multinomial(len(R), np.full(len(R), 1.0 / len(R)), size=m) / len(R) @ R
    refb.append(r)
    u = np.tile(r - p, (1, 6))
    m1, m2, h, e, o = np.split(w @ flat, sizes[:-1], axis=1)
    h, e, o = [x.reshape(m, len(names), 18) for x in (h, e, o)]
    armmeans.append(e)
    rb = (P + u)[:, None, :] ** 2
    k = ((m2 - 2 * u * m1 + u * u)[:, None, :] + h) / rb
    v = (o - 2 * e * u[:, None, :] + u[:, None, :] ** 2) / rb

    def sub(x):
        return np.stack([x[:, :, cols].mean(-1) for _, _, _, cols in regions], axis=2)

    acg.append(delta(k[:, L], k[:, N]))
    acobs.append(np.stack([delta(sub(xx)[:, L], sub(xx)[:, N]) for xx in [k, v]], axis=-1))
C = np.concatenate(acg)
Ag = np.concatenate(acobs)
M = np.concatenate(armmeans)
Rboot = np.concatenate(refb)
ql, qu = q(C)
sl, su = q(C, 18)
al, au = q(Ag)
mu, mu2 = q(M[:, N] - M[:, L])
r = risk.mean(0)
o = obs.mean(0)
hh = H.mean(0)
results = []
audit = []
for i, (l, j) in enumerate(pairs):
    tag = tags[i]
    for cell, (n, h, k) in enumerate(labels):
        x, y = r[l, cell], r[j, cell]
        er = err[:, j, cell] - err[:, l, cell]
        line = dict(
            contrast=tag,
            n=n,
            HF=h,
            nominal=k,
            reference=P[cell],
            mean_LF=P[cell] + err[:, l, cell].mean(),
            mean_NN=P[cell] + err[:, j, cell].mean(),
            delta_P_NN_minus_LF=er.mean(),
            delta_P_lower=mu[i, cell],
            delta_P_upper=mu2[i, cell],
            RMSE_LF=np.sqrt(x),
            RMSE_NN=np.sqrt(y),
            RRMSE_LF_pct=100 * np.sqrt(x) / P[cell],
            RRMSE_NN_pct=100 * np.sqrt(y) / P[cell],
            gain_pct=delta(x, y),
            lo95=ql[i, cell],
            hi95=qu[i, cell],
            sim_lo95=sl[i, cell],
            sim_hi95=su[i, cell],
            observed_RMSE_LF=np.sqrt(o[l, cell]),
            observed_RMSE_NN=np.sqrt(o[j, cell]),
            observed_RRMSE_LF_pct=100 * np.sqrt(o[l, cell]) / P[cell],
            observed_RRMSE_NN_pct=100 * np.sqrt(o[j, cell]) / P[cell],
            final_RRMSE_LF_pct=100 * np.sqrt(hh[l, cell]) / P[cell],
            final_RRMSE_NN_pct=100 * np.sqrt(hh[j, cell]) / P[cell],
            max_abs_diff=np.max(abs(er)),
            mean_abs_diff=np.mean(abs(er)),
        )
        results.append(line)

    for u, (n, h, k, cols) in enumerate(regions):

        def avg(y):
            return np.mean((y / P**2)[..., cols], axis=-1)

        x, y = avg(r[l]), avg(r[j])
        xo, yo = avg(o[l]), avg(o[j])
        xl, yl = avg(hh[l]), avg(hh[j])
        x0, y0 = (G * x - avg(risk[:, l])) / (G - 1), (G * y - avg(risk[:, j])) / (G - 1)
        loo = delta(x0, y0)
        line = dict(
            contrast=tag,
            n=n,
            HF=h,
            nominal=k,
            RRMSE_LF_pct=100 * np.sqrt(x),
            RRMSE_NN_pct=100 * np.sqrt(y),
            gain_pct=delta(x, y),
            lo95=al[i, u, 0],
            hi95=au[i, u, 0],
            gain_pp=100 * (np.sqrt(x) - np.sqrt(y)),
            observed_LF_pct=100 * np.sqrt(xo),
            observed_NN_pct=100 * np.sqrt(yo),
            observed_gain_pct=delta(xo, yo),
            obs_lo95=al[i, u, 1],
            obs_hi95=au[i, u, 1],
            direction_pct=100 * np.sqrt(avg(a.mean(0))),
            amplitude_pct=100 * np.sqrt(avg(d.mean(0))),
            final_LF_pct=100 * np.sqrt(xl),
            final_NN_pct=100 * np.sqrt(yl),
            final_LF_share_pct=100 * xl / x,
            final_NN_share_pct=100 * yl / y,
            LF_final_removal_bound_pct=delta(x, x - xl),
            leave_one_out_min=loo.min(),
            leave_one_out_max=loo.max(),
        )
        np.testing.assert_allclose(x - y, xl - yl, rtol=1e-6, atol=5.0e-18)
        audit.append(line)
        if u == 0:
            print(
                tag,
                "RRMSE/gain/CI/observed",
                *[
                    float(line[z])
                    for z in (
                        "RRMSE_LF_pct",
                        "RRMSE_NN_pct",
                        "gain_pct",
                        "lo95",
                        "hi95",
                        "observed_gain_pct",
                    )
                ],
            )
save("targets", results)
save("summary", audit)
