"""Two independent calculations of the event probability, separate from design and sampling.
For |x| and |y| very large no crossing is assumed away in the integrand.
"""

from pathlib import Path
import sys, numpy as np
from scipy.special import ndtr

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src/analytical/examples/Analytical/Analytical"))
from benchmark import BOUNDS
from benchmark import Q, L
from scipy.special import roots_legendre
from math import fsum


# The maximum over a family of affine functions of one coordinate.
def upper(a, b):
    S = []
    T = []
    I = []
    for i in np.argsort(a):
        if S and a[i] == S[-1]:
            if b[i] <= T[-1]:
                continue
            S.pop()
            T.pop()
            I.pop()
        while S:
            t = (T[-1] - b[i]) / (a[i] - S[-1])
            if t > I[-1]:
                break
            S.pop()
            T.pop()
            I.pop()
        I.append(t if S else -np.inf)
        S.append(a[i])
        T.append(b[i])
    return np.array(I), np.array(S), np.array(T)


def pdf(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def integrate(k, condition, order=32):
    B = BOUNDS[k]
    if condition == "y":
        # At |y|, safe x satisfies Lx between -B-Q(y²-1) and B-Q(y²-1).
        a = -Q[1:] / L[1:]
        b = B / L[1:]
        lo = upper(a, -b - a)
        hi = upper(-a, -b + a)
        knots = np.concatenate([lo[0], hi[0]])
        knots = np.sqrt(knots[(knots > 0.0) & (knots < 14.0**2)])
        t = np.unique(np.r_[0.0, knots, 14.0])

        def fg(z):
            r = np.searchsorted(lo[0], z * z, "right") - 1
            h = np.searchsorted(hi[0], z * z, "right") - 1
            l = lo[1][r] * z * z + lo[2][r]
            u = -(hi[1][h] * z * z + hi[2][h])
            return 2 * pdf(z) * np.minimum(1.0, ndtr(l) + ndtr(-u))

        p = 0.0
    else:
        # At x, safe y² is bounded above and below by extrema of affine functions of x.
        a = -L[1:-1] / Q[1:-1]
        b = B / Q[1:-1]
        lo = upper(np.r_[a, 0.0], np.r_[1.0 - b, 0.0])
        hi = upper(np.r_[-a, 0.0], np.r_[-1.0 - b, 0.0 - 1.0e9])
        knots = np.concatenate([lo[0], hi[0]])
        knots = knots[(knots > -B) & (knots < B)]
        t = np.unique(np.r_[-B, knots, B])

        def fg(z):
            r = np.searchsorted(lo[0], z, "right") - 1
            h = np.searchsorted(hi[0], z, "right") - 1
            l = np.maximum(0.0, lo[1][r] * z + lo[2][r])
            u = np.maximum(0.0, -(hi[1][h] * z + hi[2][h]))
            return pdf(z) * np.minimum(
                1.0, 1.0 - 2 * ndtr(-np.sqrt(l)) + 2 * ndtr(-np.sqrt(u))
            )

        p = 2 * ndtr(-B)
    v, w = roots_legendre(order)
    # sin change of variable at square-root endpoints
    a = 0.5 * (t[1:] + t[:-1])
    b = 0.5 * np.diff(t)
    z = a[:, None] + b[:, None] * np.sin(np.pi / 2 * v)
    part = fg(z) @ (w * np.pi / 2 * np.cos(np.pi / 2 * v))
    return p + fsum(b * part)


if __name__ == "__main__":
    values = np.array(
        [[integrate(k, cond, n) for k in range(3)] for cond in ("y", "x") for n in (20, 48)]
    )
    ref = np.load(root / "records/analytical.npz")["reference"][0]
    np.set_printoptions(precision=16)
    print("Condition on |Z2|, then on Z1, each at orders 20 and 48")
    print(values)
    print(
        "Maximum relative difference from recorded reference:", abs(values / ref - 1.0).max()
    )
    np.testing.assert_allclose(values / ref, np.ones_like(values), rtol=2.0e-11)
