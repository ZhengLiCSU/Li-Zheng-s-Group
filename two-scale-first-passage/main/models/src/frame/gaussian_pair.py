import numpy as np
from condlaw import pair_draw
from scipy.special import log_ndtr, ndtr, ndtri, ndtri_exp


def trunc(x, y, r, jprob, rng):
    out = np.empty(len(x))
    sd = np.sqrt(1.0 - r * r)
    c = y / np.maximum(1.0e-9, r)
    a = np.maximum(c, x)
    v = np.minimum(0.0, (y - r * a) / sd)
    logG = log_ndtr(v)
    k = r / sd * np.exp(-v * v * 0.5 - 0.9189385332046727 - logG)
    rate = a + k
    # The non-tangent fallback uses the inverse cumulative distribution.
    use = (r > 0.2) & (rate > 0.40) & (np.abs(v) < 13.0)
    b = np.flatnonzero(~use)
    out2 = out.copy()
    if b.size:
        out[b], out2[b] = pair_draw(x[b], y[b], r[b], jprob[b], rng.random((len(b), 2)))
    ix = np.flatnonzero(use)
    if len(ix) == 0:
        return out, out2
    lower = np.where(x >= 0.0, ndtr(-x) - ndtr(-a), ndtr(a) - ndtr(x))
    upper = np.exp(-0.5 * a * a - 0.9189385332046727 + logG) / np.maximum(rate, 0.01)
    frac = lower / (lower + upper + 1.0e-300)
    keep = ix
    for loop in range(180):
        u = rng.random((len(ix), 3))
        tail = u[:, 0] >= frac[ix]
        if tail.any():
            J = ix[tail]
            # Conditional density of X above the breakpoint is bounded by f(a) exp(-rate*(X-a)).
            z = -np.log1p(-u[tail, 1]) / rate[J]
            out[J] = a[J] + z
        if (~tail).any():
            J = ix[~tail]
            rand = u[~tail, 1]
            p = np.where(
                x[J] >= 0.0, ndtr(-a[J]) + rand * lower[J], ndtr(x[J]) + rand * lower[J]
            )
            out[J] = np.where(x[J] >= 0.0, -1.0, 1.0) * ndtri(
                np.clip(p, 1.0e-300, 1.0 - 1.0e-16)
            )
        t = (y[ix] - r[ix] * out[ix]) / sd[ix]
        z = out[ix] - a[ix]
        accept = log_ndtr(t) - np.where(tail, logG[ix] - k[ix] * z + 0.5 * z * z, 0.0)
        if accept.max() > 1.0e-8:
            raise ArithmeticError("proposal envelope violated")
        ix = ix[np.log(np.maximum(1.0e-300, u[:, 2])) > accept]
        if not ix.size:
            break
    if len(ix):
        raise ArithmeticError("incomplete draws of bivariate event")
    t = (y[keep] - r[keep] * out[keep]) / sd[keep]
    out2[keep] = ndtri_exp(log_ndtr(t) + np.log(np.maximum(1.0e-300, rng.random(len(keep)))))
    if (
        not np.isfinite(out + out2).all()
        or not ((out >= x - 1.0e-9) & (r * out + sd * out2 <= y + 1.0e-9)).all()
    ):
        raise ArithmeticError("event mismatch")
    return out, out2
