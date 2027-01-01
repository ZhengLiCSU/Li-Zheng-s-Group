"""Environmental mixture and conditional Gaussian harmonic sampling on an affine grid."""

from tangent import *
from rules import laplace, em, ratio, trunc
from scipy.special import ndtr, ndtri

speeds = np.array([50.0, 45.0, 40.0])
wind_shift = np.log(speeds / 35.0) / 0.12
work = D0 / "experiment"
work.mkdir(exist_ok=True)


def cell(n, r):
    folder = work / f"S{n}R{r}"
    folder.mkdir(exist_ok=True)
    return folder


def relwind(z):
    return np.exp(z[:, :1] * wind_shift - 0.5 * wind_shift**2)


def geom(A):
    sd = np.sqrt(np.maximum(np.einsum("abcd,abcd->abc", A, A), 1.0e-28))
    rho = np.einsum("abcd,abcd->abc", A[:, :, 1:], A[:, :, :-1]) / (
        sd[:, :, 1:] * sd[:, :, :-1]
    )
    return sd, rho


def law(mu, geom0, level):
    sd, rho = geom0
    x = np.concatenate([(level - mu) / sd, (level + mu) / sd], 1)
    prob = np.zeros_like(x)
    prob[:, :, 0] = ndtr(-x[:, :, 0])
    cur = x[:, :, 1:]
    prev = x[:, :, :-1]
    r = np.concatenate([rho, rho], axis=1)
    sel = (cur < 7.1) & (prev > -7.1) & (np.abs(r) < 1.0 - 1.0e-12)
    prob[:, :, 1:][sel] = laplace(cur[sel], prev[sel], r[sel])
    prob[prob < 1.0e-12] = 0.0
    assert np.isfinite(prob).all() and np.min(prob) >= 0.0
    return x, prob, prob.sum((1, 2)), level


def probabilities(n, r, z):
    A = []
    for j in range(0, len(z), 64):
        mu, X = filters(n, r, z[j : j + 64])
        a = law(mu, geom(X), 1.0)
        A.append(a[1].sum(2))
    return np.vstack(A)


def getlaw(n, r):
    with np.load(cell(n, r) / "environment.npz") as a:
        return (a["pi"], a["means"], a["cov"]), a["scale"]


def sampleenv(count, theta, rng):
    p, m, c = theta
    x = rng.standard_normal((count, 6))
    i = rng.choice(len(m), count, p=p)
    return m[i] + np.einsum("nij,nj->ni", np.linalg.cholesky(c)[i], x)


def events(X, bundle):
    _, P, L, k = bundle
    hi = np.concatenate([X >= k, X <= -k], axis=1)
    hi[:, :, 1:] = hi[:, :, 1:] & (~hi[:, :, :-1])
    C = (hi & (P > 0)).sum((1, 2))
    return C, np.where(L > 1.0e-8, C / np.maximum(1.0e-8, L), 1.0)


def harmonic(z, A, geo, bd, mask, R, rng):
    # R independent draws for each requested row, conditional on a retained entry.
    x, P, L, k = bd
    sd, rho = geo
    ii = np.flatnonzero(mask)
    if len(ii) == 0:
        return np.empty((0, R, A.shape[-1]))
    C = np.cumsum(P[ii].reshape(len(ii), -1), 1)
    val = rng.random((len(C), R)) * C[:, -1:]
    pick = np.array([np.searchsorted(u, a, side="right") for u, a in zip(C, val)]).reshape(-1)
    j = np.repeat(ii, R)
    q, h = np.divmod(pick, A.shape[2])
    a = q % A.shape[1]
    s = np.where(q < A.shape[1], 1.0, -1.0)
    e1 = A[j, a, h, :] * (s / sd[j, a, h])[:, None]
    d = x[j, q, h]
    y = rng.standard_normal((len(j), A.shape[-1]))
    g = -ndtri(np.maximum(ndtr(-d) * rng.random(len(d)), np.nextafter(0.0, 1.0)))
    sel = h > 0
    if np.any(sel):
        jj = j[sel]
        hh = h[sel] - 1
        aa = a[sel]
        a2 = A[jj, aa, hh, :] * (s[sel] / sd[jj, aa, hh])[:, None]
        cr = rho[jj, aa, hh]
        e2 = (a2 - e1[sel] * cr[:, None]) / np.sqrt(1.0 - cr * cr)[:, None]
        g[sel], g2 = trunc(d[sel], x[jj, q[sel], hh], cr, P[jj, q[sel], hh + 1], rng)
        y[sel] += (g2 - (y[sel] * e2).sum(1))[:, None] * e2
    y += (g - (y * e1).sum(1))[:, None] * e1
    return y.reshape(len(ii), R, -1)


@njit(cache=True)
def count_recip(U, P):
    n, l, h, w = U.shape
    out = np.empty((n, l))
    for i in range(n):
        for a in range(l):
            count = 0
            for j in range(h):
                prev = 0.0
                for k in range(w):
                    x = U[i, a, j, k]
                    if (x >= 1.0 and prev < 1.0 and P[i, j, k] > 0) or (
                        x <= -1.0 and prev > -1.0 and P[i, j + h, k] > 0
                    ):
                        count += 1
                    prev = x
            if count == 0:
                raise ValueError("missing conditional entry")
            out[i, a] = 1.0 / count
    return out


def sample(
    n, r, count, seed, extra=16, background=0.065, guard=0.09, width=0.975, angles=False
):
    assert 0 < background < 1 and 0 < guard < 1 and width < 1.0
    gen = [np.random.default_rng([*seed, n, r, j]) for j in range(6)]
    theta, sc = getlaw(n, r)
    z = np.empty((count, 6 + 32 * r))
    z[:, :6] = sampleenv(count, theta, gen[0])
    z[:, 6:] = gen[1].standard_normal((count, 32 * r))
    tag = gen[2].random(count)
    rand = tag < background
    wide = (~rand) & (tag < background + (1.0 - background) * guard)
    narrow = ~rand & ~wide
    z[rand, :6] = gen[2].standard_normal((rand.sum(), 6))
    z[rand, 0] += gen[2].choice(wind_shift, rand.sum())
    gden = ratio(z, theta)
    wi = relwind(z)
    res = []
    for j in range(0, count, 64):
        I = slice(j, j + 64)
        u = z[I]
        mu, A = filters(n, r, u)
        geom0 = geom(A)
        b1 = law(mu, geom0, 1.0)
        b2 = law(mu, geom0, width)
        for assign, bundle in [(narrow[I], b1), (wide[I], b2)]:
            draw = assign & (bundle[2] > 1.0e-8)
            if draw.any():
                u[draw, 6:] = harmonic(u, A, geom0, bundle, draw, 1, gen[3])[:, 0]
        X = mu + np.einsum("abcd,ad->abc", A, u[:, 6:])
        c, p = events(X, b1)
        cc, pp = events(X, b2)
        assert (p[narrow[I]] > 0).all() and (pp[wide[I]] > 0).all()
        zden = background * wi[I].mean(1) + (1.0 - background) * gden[I] * (
            (1.0 - guard) * p + guard * pp
        )
        weights = wi[I] / zden[:, None]
        assert np.isfinite(weights).all() and np.max(weights) <= 3.0 / background + 1.0e-9
        coef = gden[I] * p / zden
        part = (c > 0) & (b1[2] > 1.0e-8)
        diff = np.zeros(len(u))
        invmom = np.zeros((len(u), 2))
        if extra and part.any():
            v = harmonic(u, A, geom0, b1, part, extra, gen[4])
            k = A.shape[-1]
            y = mu[part, None] + (v @ A[part].reshape(len(v), -1, k).swapaxes(1, 2)).reshape(
                len(v), extra, A.shape[1], 400
            )
            inv = count_recip(y, b1[1][part])
            diff[part] = 1.0 - c[part] * inv.mean(1)
            invmom[part, 0] = inv.mean(1)
            invmom[part, 1] = inv.std(1)
        timeidx = np.abs(X).argmax(2)
        best = np.take_along_axis(X, timeidx[:, :, None], axis=2).squeeze(-1)
        res.append(
            dict(
                w=weights,
                outer=coef,
                delta=diff,
                peak=best,
                at=timeidx + 1,
                count=c,
                exp=b1[2],
                inv=invmom,
                sample=part,
            )
        )
        if n == 45 and r == 3:
            # Earliest predicted entry; if none, use the time of the nearest excursion.
            b = np.stack([abs(X[:, 0]), abs(X[:, 1:]).max(1)], 1)
            h = np.where(b >= 1.0, np.arange(1, 401), 401).min(2)
            first0 = np.where(h.min(1) < 401, h.min(1), b.max(1).argmax(1) + 1)
            roof = np.where(
                h.min(1) < 401, h[:, 0] <= h[:, 1], b[:, 0].max(1) >= b[:, 1].max(1)
            )
            res[-1]["timing"] = np.column_stack([first0 <= 200, first0 <= 300, roof])
        if angles:
            from direction import angular

            res[-1]["angle"] = angular(u, mu, A, X)
    return dict(z=z, **{k: np.concatenate([x[k] for x in res]) for k in res[0]})
