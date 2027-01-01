import numpy as np
from excursions import get
from excursions import laplace, projections, smoothcounts
from excursions import outer
from is_reference import MEANS
from marginal import sample
from proposal import ANCHOR
from scipy.special import ndtr, ndtri


def rectangles(mu, A, threshold=1.0):
    # order roof+, drift+, roof-, drift-.
    norm = np.maximum(np.linalg.norm(A, axis=3), 1e-14)
    R = np.einsum("nfkl,nfkl->nfk", A[:, :, 1:], A[:, :, :-1]) / (
        norm[:, :, 1:] * norm[:, :, :-1]
    )
    X = np.concatenate([(threshold - mu) / norm, (threshold + mu) / norm], axis=1)
    t = np.concatenate([R, R], axis=1)
    L = np.zeros_like(X)
    L[:, :, 0] = ndtr(-X[:, :, 0])
    a = X[:, :, 1:]
    b = X[:, :, :-1]
    sel = (a < 9.0) & (b > -9.0) & (np.abs(t) < 1.0 - 1.0e-12)
    L[:, :, 1:][sel] = laplace(a[sel], b[sel], t[sel])
    L[L < 1e-12] = 0.0
    return norm, t, X, L


def pair_draw(x, y, r, jprob, rand):
    # P(X>x,Y<=y) under a bivariate standard Gaussian.
    # Invert this tail first, then the truncated conditional distribution of Y given X.
    target = np.maximum(rand[:, 0] * jprob, np.nextafter(0.0, 1.0))
    lo = x.copy()
    hi = -ndtri(target)
    for _ in range(48):
        mid = (lo + hi) * 0.5
        ok = laplace(mid, y, r) > target
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    t = (lo + hi) * 0.5
    e = (y - r * t) / np.sqrt(1.0 - r * r)
    u = ndtri(np.maximum(rand[:, 1] * ndtr(e), np.nextafter(0.0, 1.0)))
    return t, u


def project(z, mu, A, bundle, draw, rand):
    norm, t, X, L = bundle
    n = len(z)
    idx = np.flatnonzero(draw & (L.sum((1, 2)) > 1.0e-8))
    if not len(idx):
        return
    C = np.cumsum(L[idx].reshape(len(idx), -1), 1)
    pick = (C <= rand[idx, 0, None] * C[:, -1:]).sum(1)
    lab, j = np.divmod(pick, L.shape[2])
    comp = lab % 2
    sign = np.where(lab < 2, 1.0, -1.0)
    v = z[idx, 6:].copy()
    d1 = A[idx, comp, j, :] * (sign / norm[idx, comp, j])[:, None]
    x = X[idx, lab, j]
    x1 = -ndtri(np.maximum(ndtr(-x) * rand[idx, 1], np.nextafter(0.0, 1.0)))
    ok = j > 0
    if ok.any():
        K = idx[ok]
        b = lab[ok]
        l = j[ok]
        f = comp[ok]
        r = t[K, b, l - 1]
        d2 = A[K, f, l - 1, :] * (sign[ok] / norm[K, f, l - 1])[:, None]
        d2 = (d2 - d1[ok] * r[:, None]) / np.sqrt(1.0 - r * r)[:, None]
        x1[ok], x2 = pair_draw(x[ok], X[K, b, l - 1], r, L[K, b, l], rand[K, 1:3])
        v[ok] += (x2 - (d2 * v[ok]).sum(1))[:, None] * d2
    v += (x1 - (d1 * v).sum(1))[:, None] * d1
    z[idx, 6:] = v
    # Verify membership after applying the orthogonal updates.
    assert ((d1 * v).sum(1) > x - 1.0e-9).all()
    if ok.any():
        assert (
            (A[K, f, l - 1, :] * v[ok]).sum(1) * sign[ok] / norm[K, f, l - 1]
            <= X[K, b, l - 1] + 1.0e-9
        ).all()


def proxy(z, step=96):
    """Evaluate exactly the hybrid proposal ratio without constructing large maps."""
    from is_reference import standard_logpdf

    samp = get()
    result = []
    for i in range(0, len(z), step):
        u = z[i : i + step]
        h, a, b, r = projections(u, samp.map)
        O, S = smoothcounts(h, a, b, samp.tau, samp.shift)
        alpha = np.where(S.sum(1) > 1e-220, O.sum(1) / np.maximum(S.sum(1), 1.0e-220), 1.0)
        env = outer(u) @ samp.prob * np.exp(ANCHOR * (u[:, 0] - 0.5 * ANCHOR))
        logphi = standard_logpdf(u)
        old = samp.base.log_components(u) - logphi[:, None]
        raw = np.exp(old)
        p0 = raw[:, 0]
        q0 = raw[:, 1:] @ samp.prob
        q1 = alpha * env
        mix = samp.mass
        q = mix[0] * p0 + mix[1] * q0 + mix[2] * q1
        result.append(
            np.c_[q, env, alpha, (mix[1] * q0 + mix[2] * q1) / ((1.0 - mix[0]) * env), p0, q0]
        )
    return np.vstack(result).T
