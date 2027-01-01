from functools import lru_cache

import numpy as np
import osc_density as dist
from osc_polar import integrate
from scipy.interpolate import CubicSpline
from scipy.special import gammaln


@lru_cache(None)
def scaled_integral():
    # Log of int_0^inf t^15 exp(-t^2/2+bt) dt. Positive quadrature as an independent construction.
    a = np.linspace(-26.0, 26.0, 26001)
    r, w = np.polynomial.legendre.leggauss(244)
    y = 21.0 * (1.0 + r)
    b = -0.5 * y * y + 15.0 * np.log(y)
    v = np.log(np.exp(a[:, None] * y + b) @ (21.0 * w))
    assert np.all(np.isfinite(v))
    return CubicSpline(a, v)


@lru_cache(None)
def inverse_mix():
    m, chi, v, sd, t = dist.params()
    L = []
    for k in range(len(m)):
        A = chi[k] - np.eye(18)
        B = chi[k] @ m[k, :-1]
        const = t[k] - 0.5 * (B @ m[k, :-1]) - 7.0 * np.log(2.0) - gammaln(8.0)
        L.append((A, B, const))
    return L


def angular_ratio(z):
    u = z[:, :2]
    v = z[:, 3:] / 4.0
    out = np.zeros(len(u))
    f = scaled_integral()
    for A, B, m in inverse_mix():
        tau = 1.0 + np.einsum("ij,ij->i", v @ A[2:, 2:], v)
        assert tau.min() > 0.0
        r = np.einsum("ij,ij->i", B[None, 2:] - u @ A[:2, 2:], v)
        x = r / np.sqrt(tau)
        c = np.einsum("ij,ij->i", u, B[None, :2] - 0.5 * (u @ A[:2, :2]))
        normal = abs(x) <= 26.0
        # The independent quadrature is used for the extremely rare directions outside the table.
        k = np.clip(x, -26.0, 26.0)
        out += np.exp(m + c - 8.0 * np.log(tau) + f(k))
        if not normal.all():
            return integrate(z, 0.01, 40.0, 220)
    return out
