"""Portable independent fit from development moments only. No evaluation records."""

import numpy as np
from scipy.linalg import solve

ks = [1, 2, 4, 8, 16, 32]
M = 16384
DB = 267
G = 384


def conditional(mom, beta, plan):
    k = len(beta)
    vy, c, vx = mom
    re = vy - 2 * beta * c + beta * beta * vx
    h, m = plan[:, 0, :, None], plan[:, 1, :, None]
    return ((1 / h - 1 / m) * re + (1 / m - k / M) * vy).sum(1) / k**2


def reestimate():
    d = dict(np.load("gram.npz"))
    settings = d["settings"]
    s = d["scale"].mean(0)

    def fit(train, pen, val, vp, idx, eta):
        C = train[3:, 3:][np.ix_(idx, idx)].copy()
        C[:3, :3] += pen
        w = train[3:, :3][idx]
        reg = np.maximum(0.005, np.diag(C))
        reg[:DB] = 1.0
        C.flat[:: len(C) + 1] += eta * reg
        b = solve(C, w, assume_a="pos")
        V = val[3:, 3:][np.ix_(idx, idx)]
        loss = (
            np.diag(val[:3, :3])
            + np.sum(b * (V @ b - 2 * val[3:, :3][idx]), 0)
            + np.sum(b[:3] * (vp @ b[:3]), 0)
        )
        return b, loss.mean()

    beta = np.zeros((3, len(settings), DB + 2 * G, 3))
    risks = []
    regs = []
    for i, (a, b) in enumerate([(384, 0), (0, 384), (192, 192)]):
        idx = np.r_[np.arange(DB + a), np.arange(DB + G, DB + G + b)]
        risk = []
        reg = []
        for j in range(len(settings)):
            r, eta = min(
                (fit(d["tr"], d["tp"][j], d["va"], d["vp"][j], idx, t)[1], t)
                for t in (1e-6, 1e-5, 1e-4, 0.001, 0.003, 0.01)
            )
            risk.append(r)
            reg.append(eta)
            beta[i, j, idx] = fit(d["full"], d["pen"][j], d["full"], d["pen"][j], idx, eta)[0]
        risks.append(risk)
        regs.append(reg)
    out = dict(
        beta=beta,
        s=s,
        risks=risks,
        ridge=regs,
        settings=settings,
        **{"m" + str(k): d["m" + str(k)] for k in ks},
    )
    original = dict(np.load("design.npz"))
    for key, value in out.items():
        np.testing.assert_allclose(original[key], value, rtol=1e-7, atol=1e-10)
    print("All refits verified. Validation risks", np.array(risks)[:, 0])


if __name__ == "__main__":
    reestimate()
