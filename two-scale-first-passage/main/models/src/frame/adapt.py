import numpy as np


def glm(mu, sig, idx, logtruth, nu=8.0):
    # Positive pseudocount shrinkage. Uses neither weights nor labels for unselected points.
    if len(idx) == 0:
        return mu, sig
    t = (logtruth - mu[idx]) / sig[idx]
    t = np.clip(t, -4.0, 4.0)
    center = t.sum(0) / (nu + len(idx))
    scale = np.sqrt((nu + np.square(t - center).sum(0) + nu * center**2) / (nu + len(idx)))
    return mu + sig * center, sig * scale
