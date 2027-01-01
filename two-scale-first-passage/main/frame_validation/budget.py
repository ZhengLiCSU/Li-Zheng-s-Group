"""Select under a common prospective online budget from the calibration path."""

from fit_moments import *
from pathlib import Path
import json


def best(d, cash, th, tn):
    # For each K, enumerate h, choose n from remaining time, enforce stratified nesting.
    # Start with the optimal HF-only residual allocation. Given that allocation,
    # allocate all remaining cheap evaluations by exact marginal gains.
    s = d["s"]
    report = []
    opts = []
    for k in ks:
        m = d["m" + str(k)]
        vy, c, vx = m
        b = np.divide(c, vx, out=np.zeros_like(c), where=vx > 0)
        R = np.maximum(((vy - b * c) / s**2).sum(1), 0.0)
        L = (b * b * vx / s**2).sum(1)
        H = np.ones(k, int)
        # pre-sort all marginal gains to accelerate nested allocation
        size = M // k
        j = np.arange(1, size)
        U = L[:, None] / (j * (j + 1))
        order = np.argsort(-U.ravel(), kind="stable")
        v = order // (size - 1)
        rank = order % (size - 1) + 1
        for h in range(k, min(M, int(cash / (th + tn))) + 1):
            if h > k:
                H[np.argmax(np.where(H < size, R / (H * (H + 1.0)), -1))] += 1
            n = min(M, int((cash - th * h) / tn))
            assert n >= h
            cts = H + np.bincount(v[rank >= H[v]][: n - h], minlength=k)
            assert cts.sum() == n and (cts >= H).all()
            loss = (conditional(m, b, np.stack([H, cts])[None])[0] / s**2).mean()
            opts.append((loss, k, n, h, H.copy(), cts, b))
            report.append([k, n, h, th * h + tn * n, loss])
    loss, k, n, h, H, cts, b = min(opts, key=lambda x: x[0])
    return dict(k=k, n=n, h=h, H=H, N=cts, b=b, loss=loss), report


if __name__ == "__main__":
    d = dict(np.load("design.npz"))
    c = json.loads(Path("cal/times1.json").read_text())
    th = c["hf"] / 256
    tn = c["nn"] / 4096
    ta = c["angular"] / 2048
    fixed = c["screen"] + c["init"] + c["project"]
    f0 = c["screen"] - c["aux_part"] + c["init"]
    limit = fixed + 2048 * (ta + tn) + 32 * th
    times = fixed + d["settings"][:, 0] * (ta + tn) + d["settings"][:, 1] * th
    print("common allowance", limit, "projection times", times, flush=True)
    fits = []
    for i in [1, 2]:
        k = np.argmin(np.where(times <= limit + 1.0e-7, d["risks"][i], np.inf))
        fits.append(k)
        print("arm", i, d["settings"][k])
    assert np.all(d["settings"][fits] == [2048, 32])
    opt, report = best(d, limit - f0, th, tn)
    np.savetxt(
        "frontier.csv",
        report,
        delimiter=",",
        header="strata,nn,hf,variable_seconds,predicted_loss",
    )
    print("nested forecasts", opt["k"], opt["n"], opt["h"], f0 + tn * opt["n"] + th * opt["h"])
    np.savez(
        "budget_refit.npz",
        **opt,
        cap=limit,
        times=times,
        fixedMF=f0,
        th=th,
        tn=tn,
        ta=ta,
        arms=fits,
    )
    print("unfitted time units", th, tn, ta)
