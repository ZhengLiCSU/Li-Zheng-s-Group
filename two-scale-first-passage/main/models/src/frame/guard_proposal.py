import numpy as np


def fraction(v, U, factor=0.25):
    a = v["exp"].sum(1)
    b = U["exp"].sum(1)
    return np.where(
        b > 1.0e-8, np.minimum(0.4, factor * b / np.maximum(a + factor * b, 1.0e-80)), 0.0
    )
