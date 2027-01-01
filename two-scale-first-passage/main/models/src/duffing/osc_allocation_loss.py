from functools import lru_cache
from math import exp, log, sqrt

import numpy as np
import osc_draw as base
from numba import njit
from osc_measure import inverse_mix, scaled_integral


@lru_cache(None)
def pars():
    a, b, c = zip(*inverse_mix())
    ix = np.tril_indices(16)
    coef = np.array([z[2:, 2:][ix] * (1.0 + (ix[0] != ix[1])) for z in a])
    return np.stack(a), np.stack(b), np.array(c), coef


@njit(cache=True)
def fastq(x, a, b, c, u, pp, l):
    z = np.zeros(len(x))
    bad = False
    v = np.empty(16)
    f = np.empty(136)
    for i in range(len(x)):
        e = x[i, 0]
        g = x[i, 1]
        kk = 0
        for j in range(16):
            v[j] = 0.25 * x[i, j + 3]
            for t in range(j + 1):
                f[kk] = v[j] * v[t]
                kk += 1
        for n in range(len(c)):
            q = 1.0
            for j in range(17):
                k = 8 * j
                q += (
                    (f[k] * u[n, k] + f[k + 1] * u[n, k + 1])
                    + (f[k + 2] * u[n, k + 2] + f[k + 3] * u[n, k + 3])
                ) + (
                    (f[k + 4] * u[n, k + 4] + f[k + 5] * u[n, k + 5])
                    + (f[k + 6] * u[n, k + 6] + f[k + 7] * u[n, k + 7])
                )
            r = 0.0
            for j in range(16):
                r += v[j] * (b[n, j + 2] - e * a[n, 0, j + 2] - g * a[n, 1, j + 2])
            s = r / sqrt(q)
            if abs(s) > 26.0:
                bad = True
                continue
            ix = max(0, min(25999, int((s + 26.0) * 500.0)))
            h = s - l[ix]
            k0 = pp[ix]
            E = ((k0[0] * h + k0[1]) * h + k0[2]) * h + k0[3]
            m = (
                c[n]
                + e * b[n, 0]
                + g * b[n, 1]
                - 0.5 * (a[n, 0, 0] * e * e + 2.0 * a[n, 0, 1] * e * g + a[n, 1, 1] * g * g)
            )
            z[i] += exp(m - 8.0 * log(q) + E)
    return z, bad


def ratio(x):
    f = scaled_integral()
    a, flag = fastq(x, *pars(), np.ascontiguousarray(f.c.T), f.x)
    if flag:
        return base.angular_ratio(x)
    return a


@lru_cache(None)
def distributions():
    from screen import gaussian_parameters

    return gaussian_parameters()[:3]


def directions(M, seed):
    mu, C, p = distributions()
    rng = np.random.default_rng(seed)

    def gen(n):
        ind = rng.choice(len(mu) + 1, size=n, p=np.r_[p, 0.1])
        z = rng.standard_normal((n, 19))
        for k in range(len(mu)):
            mask = ind == k
            z[mask] = z[mask] @ C[k].T + mu[k]
        return z

    return base.polar(np.concatenate([gen(min(8192, M - i)) for i in range(0, M, 8192)]))


def screening(seed, M=131072):
    z = directions(M, seed)
    q = ratio(z)
    blocks = []
    for start in range(0, M, 2048):
        end = start + 2048
        v = base.compactmap(z[start:end])
        b, r = base.evaluate_directions(-1, v, np.empty((len(v), 0)), q[start:end])
        blocks.append((v, b * base.nom, r))
    v, b, r = [np.concatenate(a) for a in zip(*blocks)]
    return z, q, v, b, r
