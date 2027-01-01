from functools import lru_cache

import numpy as np
from numba import njit
from osc_band import mid
from osc_band import nom
from osc_cells import MESH
from osc_draw import sign_at
from osc_generate import KNOTS
from osc_law import threshold
from osc_mesh import CFG, profile_count, profile_grid_points, response_batch
from osc_polar import density
from osc_polar import probcut
from osc_predict import ref0


@njit(cache=True)
def refine_cells(Y, G, n, tau, damping, power, rule, dm):
    # Cost for spacing delta behaves proportionally to integral of a(s)*delta^p
    # under a local model. Hölder gives the continuous optimal point density
    # as a(s)^(1/(1+p)). Coarse points remain part of the refined control.
    K = G.shape[1]
    new = np.empty((len(Y), n))
    ZZ = np.empty(K + 2)
    ZZ[0] = 1.5
    ZZ[-1] = 5.5
    A = np.empty(K + 2)
    out = np.empty(K + 1)
    count = np.empty(K + 1, dtype=np.int64)
    w = np.empty(profile_count)
    Z = np.empty(profile_count + 1)
    h = 4.0 / profile_count
    Z[0] = 0.0
    for r in range(len(Y)):
        ZZ[1 : K + 1] = G[r]
        A[0] = Y[r, 0] - 0.45 * (G[r, 0] - 1.5)
        A[-1] = Y[r, -1] + 0.45 * (5.5 - G[r, -1])
        A[1 : K + 1] = Y[r]
        j = 0
        for i in range(profile_count):
            s = 1.5 + (i + 0.5) * h
            while s > ZZ[j + 1]:
                j += 1
            gap = ZZ[j + 1] - ZZ[j]
            u = (s - ZZ[j]) / gap
            y = A[j] + u * (A[j + 1] - A[j])
            # Roughness in the coarse log-peak profile.
            dr = A[j + 1] - A[j]
            rr = abs(dr - 0.45 * gap)
            if j > 0 and ZZ[j] > ZZ[j - 1]:
                rr = max(rr, abs(dr - (A[j] - A[j - 1]) * gap / (ZZ[j] - ZZ[j - 1])))
            if j < K and ZZ[j + 2] > ZZ[j + 1]:
                rr = max(rr, abs(dr - (A[j + 2] - A[j + 1]) * gap / (ZZ[j + 2] - ZZ[j + 1])))
            sd = tau * (0.012 + 0.12 * gap + 0.17 * rr)
            if j == 0 or j == K:
                sd = tau * (0.034 + 0.22 * min(0.6, abs(s - ZZ[K] if j == K else s - ZZ[1])))
            grade = 0.0
            for f in range(3):
                a = abs(y + mid[f] - threshold[f])
                x = a / sd
                if rule == 0:
                    p = 1.0 / (1.0 + x * x) ** 2
                elif rule == 1:
                    p = np.exp(-x)
                elif rule == 2:
                    p = np.exp(-0.5 * x * x)
                else:
                    p = 1.0 / (1.0 + x * x)
                grade += p / (nom[f] * ref0[f])
            cost = dm[i] * grade / max(sd, 0.02)
            w[i] = (damping + cost) ** power
            Z[i + 1] = Z[i] + w[i]
        for j in range(K + 1):
            out[j] = Z[int(round((ZZ[j + 1] - 1.5) / h))] - Z[int(round((ZZ[j] - 1.5) / h))]
            count[j] = 0
        for r0 in range(n):
            best = -1.0
            pick = 0
            for j in range(K + 1):
                t = count[j] + (1.0 if j > 0 and j < K else 0.50)
                reward = out[j] / pow(1.0 / (t**-2.0 - (t + 1.0) ** -2.0), 1.0 / 3.0)
                if reward > best:
                    best = reward
                    pick = j
            count[pick] += 1
        p0 = 0
        for j in range(K + 1):
            n0 = count[j]
            left = int(round((ZZ[j] - 1.5) / h))
            ix = left
            for k in range(n0):
                gap = (
                    (k + 1.0) / (n0 + 1.0)
                    if not (j == 0 or j == K)
                    else (k + (0.5 if j == 0 else 1.0)) / (n0 + 0.5)
                )
                t = Z[left] + out[j] * gap
                while ix < profile_count - 1 and Z[ix + 1] < t:
                    ix += 1
                new[r, p0] = 1.5 + h * (ix + (t - Z[ix]) / w[ix])
                p0 += 1
        assert p0 == n
    return new


def refine_profile(z, y, ic, k, mode):
    G = KNOTS[ic]
    extra = refine_cells(y, G, k, *CFG[mode], density(profile_grid_points))
    B = response_batch(z, extra)
    grid = np.column_stack([G, extra])
    both = np.column_stack([y, np.log(B)])
    rank = np.argsort(grid, axis=1)
    xx = np.take_along_axis(grid, rank, axis=1)
    assert np.diff(xx, axis=1).min() > 1.0e-8
    return np.take_along_axis(both, rank, axis=1), xx
