"""A matched two-model nested multifidelity Monte Carlo comparison under the frame proposal.
The single- and eight-stratum designs use only archived physical responses.
For each stratum, fit the control coefficient before evaluation, then use
mean(Y_h)+beta*(mean(X_n)-mean(X_h)), where h <= n and both samples are nested.
Y and X are the likelihood-weighted true and predicted first-passage indicators.
"""

import numpy as np

N = 16384
nom = np.array([0.00245, 0.00043, 0.000031])
D = list((n, h) for n in (2048, 4096, 8192) for h in (32, 64))
strata = (1, 8)
S = 32


def data(w, y, F, lo, up):
    assert w.shape == (N, 3) and F.shape == (N, 2, 11) and y.shape == (N, 2)
    assert (
        np.all(w > 0)
        and np.isfinite(y).all()
        and np.isfinite(F).all()
        and np.isfinite(w).all()
    )
    # Stratum ranks are computed from the screening responses alone.
    key = np.maximum(lo.max(1), up.max(1))
    y0 = w * (y.max(1) >= 1)[:, None]
    x0 = w * (F[:, :, 0].max(1) >= 1)[:, None]
    return key, np.c_[y0, x0]


def groups(a, v, k):
    return v[np.argsort(a, kind="stable")].reshape(k, N // k, 6) if k > 1 else v[None]


def moments(x):
    delta = x - x.mean(axis=1, keepdims=True)
    y, c = delta[:, :, :3], delta[:, :, 3:]
    return np.stack([(d * e).sum(1) / (x.shape[1] - 1) for d, e in [(y, y), (y, c), (c, c)]])


def allocate(s, total, counts):
    # Equal stratum masses. The marginal reduction for moving from j to j+1 is s/[j*(j+1)].
    if len(s) == 1:
        return np.array([total])
    z = np.asarray(counts, dtype=int).copy()
    assert z.sum() <= total and ((z >= 1) & (z <= N // len(z))).all()
    for _ in range(total - z.sum()):
        z[np.argmax(np.where(z < N // len(z), s / (z * (z + 1.0)), -1.0))] += 1
    assert not np.any(z > N // len(z))
    return z


def conditional(mom, beta, plan):
    k = len(beta)
    vy, c, vx = mom
    re = vy - 2 * beta * c + beta * beta * vx
    h, m = plan[:, 0, :, None], plan[:, 1, :, None]
    return ((1 / h - 1 / m) * re + (1 / m - k / N) * vy).sum(1) / k**2


def checkone(g, i, k, x, plan, beta):
    # 32 actual starts, uniformly permuted without replacement within each stratum.
    # Given all screened inputs, the first h responses are paired with their corresponding predictions.
    rng = np.random.default_rng([29413569, 56807, g, i, k])
    a = x.shape[1]
    perms = rng.permuted(np.broadcast_to(np.arange(a, dtype=np.int32), (S, k, a)), axis=2)
    out = np.zeros((len(D), S, 3))
    for r in range(k):
        p = perms[:, r]
        nhs = plan[:, 0, r]
        ms = plan[:, 1, r]
        maxh = nhs.max()
        maxm = ms.max()
        yl = x[r, p[:, :maxh], :3].cumsum(1)
        xl = x[r, p[:, :maxm], 3:].cumsum(1)
        for d, (n, h) in enumerate(D):
            nh, m = nhs[d], ms[d]
            out[d] += (
                yl[:, nh - 1] / nh + beta[r] * (xl[:, m - 1] / m - xl[:, nh - 1] / nh)
            ) / k
    return out
