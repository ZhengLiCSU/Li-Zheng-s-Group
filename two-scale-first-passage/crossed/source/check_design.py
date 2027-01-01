"""Independent numerical checks on loads, equilibrium, entry rates and fixed-size sampling.
Run in the source directory. Fitted weights and held-out events are not required.
"""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from structures import height, loads, wn, eta, k0, stiff, MS, delta0, check
from rules import laplace, allocation, phaseplan, draw


def correlation():
    # Linear coefficients of the conditional random wind obtained directly from applied forces.
    U = np.array([4.0, 0.3, -0.15, 0.5, -0.1, 0.1])
    out = []
    for n in (30, 45):
        v = []
        for rank in (1, 3):
            z = np.r_[U, np.zeros(32 * rank)]
            base = loads(z, n, rank)
            dynamic = []
            for j in range(32 * rank):
                row = z.copy()
                row[j + 6] = 1.0
                dynamic.append((loads(row, n, rank) - base)[:, [1, 68, 200, 400]])
            A = np.stack(dynamic, axis=-1)
            v.append(np.einsum("itk,isk->its", A, A))
            q = A / np.linalg.norm(A, axis=2)[:, :, None]
            R = np.einsum("itk,jtk->tij", q, q)
            separation = height[:n, None] - height[None, :n]
            reference = (
                np.ones((n, n)) if rank == 1 else 0.6 + 0.4 * np.cos(np.pi * separation / 162)
            )
            np.testing.assert_allclose(
                R, np.broadcast_to(reference, R.shape), rtol=0, atol=5e-11
            )
            assert np.all(np.linalg.matrix_rank(R, tol=1e-8) == rank)
            out.append(np.abs(R - reference).max())
            print(n, rank, "correlation between floors 1 and 16", R[0, 0, 15])
        np.testing.assert_allclose(v[0], v[1], rtol=2e-10, atol=1e-7)
    print("Maximum spatial correlation difference", max(out))


def entries():
    # Direct one-dimensional conditional quadrature checks the bivariate projection probabilities.
    x, y, r = np.meshgrid(
        np.array([-2.0, -0.3, 0.2, 1.4, 4.0]),
        np.array([-1.0, 0.25, 3.5]),
        np.array([-0.95, -0.3, 0.6, 0.95, 0.9995]),
    )
    x, y, r = x.ravel(), y.ravel(), r.ravel()
    q = laplace(x, y, r)

    def integral(l, u, rho):
        h = np.sqrt(1 - rho * rho)
        f = lambda t: np.exp(-0.5 * t * t) / np.sqrt(2.0 * np.pi) * ndtr((u - rho * t) / h)
        return quad(
            f,
            l,
            12.0,
            points=[u / rho] if l < u / rho < 12.0 else None,
            epsabs=1e-14,
            epsrel=1e-12,
        )[0]

    a = np.array([integral(*row) for row in zip(x, y, r)])
    print(len(q), "entry rates, max absolute difference", np.max(np.abs(q - a)))
    np.testing.assert_allclose(q, a, atol=5e-14, rtol=2e-12)


def selection():
    # Integrate exactly over intervals of the random start on a small population.
    rng = np.random.default_rng(89142)
    worst = 0.0
    for size in (3, 7, 16, 31):
        p = allocation(np.exp(rng.standard_normal(41) * 3), size, 0.02)
        for trial in range(5):
            plan = phaseplan(p, rng.permutation(len(p)))
            knots = np.unique(np.r_[0.0, np.mod(plan[-1], 1.0), 1.0])
            marginal = np.zeros_like(p)
            for lo, hi in zip(knots[:-1], knots[1:]):
                if hi - lo < 1e-13:
                    continue
                sel = draw(plan, (lo + hi) / 2)
                assert len(sel) == len(set(sel)) == size
                marginal[sel] += hi - lo
            np.testing.assert_allclose(p, marginal, atol=1.0e-11, rtol=0.0)
            worst = max(worst, np.max(abs(p - marginal)))
    print("Maximum inclusion probability difference", worst)


if __name__ == "__main__":
    assert np.isclose(2 * np.pi / wn[0], 4.20, rtol=1.0e-12) and stiff[-1] == 0.6 * k0
    assert np.isclose(delta0, 0.0072) and eta == 0.02 and MS == 1200000.0
    check()
    correlation()
    entries()
    selection()
