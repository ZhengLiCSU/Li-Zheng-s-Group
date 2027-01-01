import numpy as np
from excursions import get
from excursions import outer
from is_reference import MEANS
from proposal import ANCHOR


def ratio(v, theta):
    prob, mean, cov = theta
    R = np.zeros(len(v))
    x = v[:, :6]
    for i, k in enumerate(prob):
        y = x - mean[i]
        R += k * np.exp(
            0.5
            * (
                (x * x).sum(1)
                - ((y @ np.linalg.inv(cov[i])) * y).sum(1)
                - np.linalg.slogdet(cov[i])[1]
            )
        )
    return R


def sample(n, theta, rng):
    prob, mean, cov = theta
    x = rng.standard_normal((n, 38))
    ix = rng.choice(len(prob), n, p=prob)
    for j, m in enumerate(mean):
        a = ix == j
        x[a, :6] = (x[a, :6] @ np.linalg.cholesky(cov[j]).T) + m
    return x
