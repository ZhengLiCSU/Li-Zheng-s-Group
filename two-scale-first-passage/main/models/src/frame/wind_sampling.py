import time

import numpy as np
from condlaw import project, proxy, rectangles
from coupled_fit import screening
from dual_trigger import stats as info
from excursions import get
from fc_opt import nom
from fd_online import M
from guard_proposal import fraction
from harmonic_draws import replicas, replicas_count
from is_reference import MEANS
from marginal import ratio
from marginal import sample
from slicecontrol import sample as angular_slice
from transfer import matrices
from upper_response import matrices as upper
from wind_mixture import mixture


def block(z, choose, rand, rand_mix, rng, R, with_L):
    mu, A = matrices(z)
    up, B = upper(z)
    lower = rectangles(mu, A)
    higher = rectangles(up, B)
    f = fraction({"exp": lower[-1].sum(2)}, {"exp": higher[-1].sum(2)}, 0.5)
    top = rand_mix < f
    project(z, mu, A, lower, choose & ~top, rand)
    project(z, up, B, higher, choose & top, rand)
    primary = info(z, mu, A, lower)
    additional = info(z, up, B, higher)
    N = primary["obs"].sum(1)
    K = (N > 0) & (primary["exp"].sum(1) > 1.0e-8)
    if not (
        (primary["hit"][choose & ~top] > 0.0).all()
        and (additional["hit"][choose & top] > 0.0).all()
    ):
        raise ArithmeticError("conditional sample failure")
    h = np.zeros((len(z), R + 1))
    if K.any():
        P = [x[K] for x in lower]
        y = replicas(z[K], mu[K], A[K], P, R, rng)
        s = mu[K, None] + (
            np.concatenate([z[K, None, 6:], y], 1)
            @ A[K].reshape(K.sum(), -1, 32).swapaxes(1, 2)
        ).reshape(K.sum(), R + 1, 2, -1)
        count = replicas_count(s, P[-1])
        np.testing.assert_allclose(1.0 / count[:, 0], N[K])
        h[K] = count
    ll = angular_slice(z, mu, A, 2).mean(1) if with_L else None
    return primary, additional, f, h, ll


def generate_inputs(seed, M0=16384, R=16, step=160, with_L=False):
    t = time.perf_counter()
    s = get()
    g = mixture()
    r = [np.random.default_rng([*seed, i]) for i in range(7)]
    z = sample(M0, g, r[0])
    tags = r[1].random(M0)
    a = tags < 0.05
    b = (~a) & (tags < 0.05 + 0.95 * s.mass[0])
    if a.any():
        z[a] = s.sample(a.sum(), r[2])
    if b.any():
        z[b] = s.ref.sample(b.sum(), r[3])
    sel = ~(a | b)
    rand = r[4].random((M0, 3))
    top = r[5].random(M0)
    t0 = time.perf_counter()
    raw = []
    for i in range(0, M0, step):
        S = slice(i, i + step)
        raw.append(block(z[S], sel[S], rand[S], top[S], r[6], R, with_L))
    t1 = time.perf_counter()
    v, u, f, H, L = [
        {k: np.concatenate([x[k] for x in ds]) for k in ds[0]}
        if isinstance(ds[0], dict)
        else (np.concatenate(ds) if ds[0] is not None else None)
        for ds in zip(*raw)
    ]
    qold, _, _, _, p0, _ = proxy(z)
    q = (
        0.05 * qold
        + 0.95 * s.mass[0] * p0
        + 0.95 * (1.0 - s.mass[0]) * ratio(z, g) * ((1.0 - f) * v["hit"] + f * u["hit"])
    )
    w = np.exp(z[:, :1] * MEANS - 0.5 * MEANS**2) / q[:, None]
    assert (
        np.min(q) > 0.0
        and np.isfinite(w).all()
        and np.isfinite(z).all()
        and np.isfinite(H).all()
    )
    return (
        z,
        w,
        v,
        u,
        H,
        L,
        dict(
            n=M0,
            R=R,
            eligible=int((H[:, 0] > 0).sum()),
            fresh=int(sel.sum()),
            upper=int((sel & (top < f)).sum()),
            seconds=np.diff([t, t0, t1, time.perf_counter()]),
        ),
    )
