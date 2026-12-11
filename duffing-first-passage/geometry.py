from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtr


def local_geometry(z, margin, ridge=0.05):
    z = np.asarray(z, float)
    m = np.asarray(margin, float)
    scale = np.maximum(z.std(0), 0.1)
    x = (z - z.mean(0)) / scale
    M, d = x.shape
    k = min(M - 1, min(48, 2 * d + 8))
    distance, near = cKDTree(x).query(x, k=k + 1, workers=1)
    near = near[:, 1:]
    difference = x[near] - x[:, None, :]
    width = np.maximum(distance[:, -1] ** 2, 1e-12)
    weight = np.exp(-np.sum(difference * difference, 2) / width[:, None])
    matrix = np.einsum("mki,mk,mkj->mij", difference, weight, difference)
    penalty = ridge * np.maximum(np.trace(matrix, axis1=1, axis2=2) / d, 1e-12)
    matrix += penalty[:, None, None] * np.eye(d)
    target = m[near, 0] - m[:, None, 0]
    rhs = np.einsum("mki,mk,mk->mi", difference, weight, target)
    gradient = np.linalg.solve(matrix, rhs[..., None])[..., 0]
    return dict(x=x, gradient=gradient, coordinate_scale=scale, k=k, ridge=ridge)


def local_calibration(x, m, gradient, past, observed, remaining, radii):
    past = np.asarray(past, int)
    remaining = np.asarray(remaining, int)
    xq = x[remaining]
    n = len(remaining)
    if not len(past):
        return dict(
            shift=np.zeros(n),
            shift_gradient=np.zeros_like(xq),
            sigma=np.full(n, 0.05),
            support_mass=np.zeros(n),
        )
    errors = np.asarray(observed) - m[past]
    np.testing.assert_allclose(
        errors, errors[:, [0]] + np.zeros_like(errors), atol=2e-12, rtol=1e-08
    )
    delta = errors[:, 0]
    xp = x[past]
    radii = np.asarray(radii, float)
    assert radii.shape == (len(past),) and np.all(radii > 0)
    distance2 = np.maximum(
        np.sum(xq * xq, 1)[:, None] + np.sum(xp * xp, 1)[None, :] - 2 * xq @ xp.T, 0
    )
    relative = np.sqrt(distance2) / radii[None, :]
    taper = np.maximum(1 - relative, 0.0)
    response_difference = m[remaining, 0, None] - m[past, 0][None, :]
    response_kernel = np.exp(-0.5 * (response_difference / 0.1) ** 2)
    kernel = taper**4 * (1 + 4 * relative) * response_kernel
    mass = kernel.sum(1)
    denominator = 1 + mass
    shift = kernel @ delta / denominator
    centered = delta[None, :] - shift[:, None]
    coefficient = -20 * taper**3 * response_kernel / radii[None, :] ** 2
    weighted = coefficient * centered
    input_gradient = xq * weighted.sum(1)[:, None] - weighted @ xp
    response_coefficient = np.sum(
        kernel * (-response_difference / 0.1**2) * centered, axis=1
    )
    shift_gradient = (
        input_gradient + response_coefficient[:, None] * gradient[remaining]
    ) / denominator[:, None]
    sigma = np.sqrt(0.05**2 + np.sum(kernel * centered**2, axis=1) / denominator)
    assert (
        np.isfinite(shift).all()
        and np.isfinite(shift_gradient).all()
        and np.isfinite(sigma).all()
    )
    return dict(
        shift=shift, shift_gradient=shift_gradient, sigma=sigma, support_mass=mass
    )


def prediction(w, s, m, x, gradient, past, observed, remaining, radii):
    local = local_calibration(x, m, gradient, past, observed, remaining, radii)
    corrected = m[remaining] + local["shift"][:, None]
    pi = (corrected >= 0).astype(float)
    corrected_gradient = gradient[remaining] + local["shift_gradient"]
    norm = np.maximum(np.linalg.norm(corrected_gradient, axis=1), 0.05)
    distance = np.min(abs(corrected) / norm[:, None], axis=1)
    error_risk = ndtr(-abs(corrected) / local["sigma"][:, None])
    scale = np.maximum(np.mean(w * s, axis=0), 1e-12)
    risk = np.sum((w[remaining] / scale) ** 2 * error_risk, axis=1)
    return dict(
        pi=pi,
        corrected=corrected,
        b=w[remaining] * (pi - s[remaining]),
        distance=distance,
        risk=risk,
        error_risk=error_risk,
        **local,
    )


class LocalGeometry:
    def __init__(self, z, m, x, gradient):
        self.z = z
        self.m = m
        self.x = x
        self.gradient = np.array(gradient, copy=True)
        self.scale = np.maximum(z.std(0), 0.1)
        self.mean = z.mean(0)
        np.testing.assert_allclose(
            x, (z - self.mean) / self.scale, rtol=1e-12, atol=1e-12
        )
        self.tree = cKDTree(x)
        self.extra_x = []
        self.extra_m = []
        self.steps = []
        self.radius_cache = {}

    def radii_for(self, past):
        k = min(128, len(self.x) - 1)
        for j in past:
            j = int(j)
            if j not in self.radius_cache:
                distances, _ = self.tree.query(self.x[j], k=k + 1)
                self.radius_cache[j] = 2 * max(float(distances[-1]), 0.05)
        return np.asarray([self.radius_cache[int(j)] for j in past], float)

    def add(self, j, rng, cheap_margin):
        M, d = self.x.shape
        k = min(M - 1, 48, 2 * d + 8)
        distances, _ = self.tree.query(self.x[j], k=k + 1)
        radius = max(float(distances[-1]), 0.05)
        delta = rng.normal(size=(5, d)) * (0.35 * radius / np.sqrt(d))
        xx = self.x[j] + np.concatenate((delta, -delta), axis=0)
        zz = xx * self.scale + self.mean
        mm = np.asarray(cheap_margin(zz), float)
        assert mm.shape == (10, self.m.shape[1]) and np.isfinite(mm).all()
        self.extra_x.extend(xx.tolist())
        self.extra_m.extend(mm.tolist())
        allx = np.concatenate((self.x, np.asarray(self.extra_x)), axis=0)
        allm = np.concatenate((self.m, np.asarray(self.extra_m)), axis=0)
        _, affected = self.tree.query(self.x[j], k=min(64, M))
        affected = np.atleast_1d(affected)
        distance, near = cKDTree(allx).query(self.x[affected], k=k + 1)
        near = near[:, 1:]
        diff = allx[near] - self.x[affected, None, :]
        width = np.maximum(distance[:, -1] ** 2, 1e-12)
        weight = np.exp(-np.sum(diff * diff, 2) / width[:, None])
        matrix = np.einsum("mki,mk,mkj->mij", diff, weight, diff)
        penalty = 0.05 * np.maximum(np.trace(matrix, axis1=1, axis2=2) / d, 1e-12)
        matrix += penalty[:, None, None] * np.eye(d)
        target = allm[near, 0] - self.m[affected, None, 0]
        rhs = np.einsum("mki,mk,mk->mi", diff, weight, target)
        updated = np.linalg.solve(matrix, rhs[..., None])[..., 0]
        change = float(
            np.mean(np.linalg.norm(updated - self.gradient[affected], axis=1))
        )
        self.gradient[affected] = updated
        self.steps.append(
            dict(radius=radius, affected_count=len(affected), gradient_change=change)
        )
        return (zz, mm, self.steps[-1])
