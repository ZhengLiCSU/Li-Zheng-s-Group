import numpy as np
from numba import njit


@njit(cache=True)
def calc(x, a, double, kind, cols, boost, out, flat):
    # Each component is a kernel in standardised log distance, including its spatial envelope.
    M = len(x)
    K = 1 + double
    A = a[: K * cols].reshape(K, cols)
    gamma = 0.0 if kind not in (1, 3) else np.exp(a[-2])
    score = np.empty(M)
    for i in range(M):
        v = 0.0
        for k in range(K):
            s = A[k, 0] + (A[0, 0] if k > 0 else 0.0)
            b = A[k, 1]
            for t in range(cols - 2):
                s += a[K * cols + double + t] * min(3.0, max(-3.0, x[i, t + 1]))
            l = x[i, 1] if not boost else 0.0
            if boost:
                for t in range(2, cols):
                    l += x[i, t - 1] * A[k, t]
            if k > 0:
                l += a[K * cols + k - 1]
            width0 = np.exp(s)
            z = (x[i, 0] - b) / width0
            if flat and k == K - 1:
                val = l
                der = 0.0
                term = 0.0
                ab = 1.0
            elif kind == 0:
                val = l - 0.5 * z * z
                der = z
            elif kind == 1:
                val = l - 0.5 * (1 + gamma) * np.log1p(z * z / gamma)
                der = (1 + gamma) * z / (gamma + z * z)
            elif kind == 3:
                ab = np.sqrt(z * z + 1.0e-5)
                term = ab**gamma
                val = l - term
                der = gamma * z * term / (z * z + 1.0e-5)
            else:
                ab = np.sqrt(z * z + 1.0e-5)
                val = l - ab
                der = z / ab
            val = np.exp(min(60.0, val))
            v += val
            out[k, 0, i] = val
            out[k, 1, i] = der * z
            out[k, 2, i] = der / width0
            if kind == 3:
                out[k, 3, i] = -gamma * term * np.log(ab)
            if kind == 1 and not (flat and k == K - 1):
                out[k, 3, i] = -0.5 * gamma * np.log1p(z * z / gamma) + 0.5 * der * z
        score[i] = v
    return score


def rawscore(x, law):
    a = np.array(law["a"])
    return calc(
        x,
        a,
        law["K"] - 1,
        law["kind"],
        law["cols"],
        True,
        np.zeros((law["K"], 4, len(x))),
        law["flat"],
    )
