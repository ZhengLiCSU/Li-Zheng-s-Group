"""Fit an excursion mixture on independent pilot inputs (Algorithm 3)."""

import numpy as np
from scipy.optimize import minimize

from forest import Forest, best_forest, components, mass_matrix, sign_pair
from sampling import Proposal


def _fit_weights(columns, loss, fixed, start):
    """Solve the convex mixture problem in Eq. (10) on the current forests."""
    scale = loss @ (1.0 / (fixed + columns @ start))

    def objective(w):
        inv = 1.0 / (fixed + columns @ w)
        return loss @ inv / scale, -(loss * inv**2) @ columns / scale

    result = minimize(
        objective, start, method="SLSQP", jac=True,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                     "jac": lambda w: np.ones_like(w)},
        bounds=[(0, 1)] * len(start), options={"ftol": 1e-10, "maxiter": 300},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    w = np.maximum(result.x, 0)
    return w / w.sum()


def _scores(h, coeff):
    """S_uv is the weighted sum of min(h_u, h_v) over pilot failures."""
    m = h.shape[1]
    score = np.zeros((m, m))
    # Only positive entries can contribute. Chunk by active vertices.
    rows, vertices = np.nonzero(h)
    for start in range(0, len(rows), 2048):
        i = rows[start:start + 2048]
        u = vertices[start:start + 2048]
        values = np.minimum(h[i, u, None], h[i]) * coeff[i, None]
        np.add.at(score, u, values)
    # Symmetric mixture of the two harmonic signs.
    return 0.5 * (score + np.roll(score, (m // 2, m // 2), axis=(0, 1)))


def refit(basis, z, weights, peak, limits, scales, tolerance=0.001, max_updates=14):
    """Optimize links and weights for fixed directions, bands and Gaussian laws.

    z and weights are independent pilot inputs and their phi/q_p ratios.
    peak contains their reduced-model peaks. The returned relative bound
    applies to the fitted pilot objective, conditional on this basis.
    """
    if tolerance < 0 or max_updates < 0:
        raise ValueError("The stopping tolerance and update limit must be nonnegative.")
    event = np.asarray(peak)[:, None] >= limits
    scales = np.asarray(scales)
    if np.any(scales <= 0) or scales.shape != (event.shape[1],):
        raise ValueError("Supply a positive probability scale for each limit.")
    if not event.any(axis=0).all():
        raise ValueError("Each limit needs at least one pilot exceedance.")
    keep = event.any(axis=1)
    x, fixed, factor = basis.factors(z[keep])
    loss = weights[keep] * (event[keep] / scales**2).mean(axis=1) / len(z)
    projected = [x @ bank.T for bank in basis.banks]
    lower = basis.levels - basis.width / 2

    def activity(group, band):
        return np.clip((projected[group] - lower[band]) / basis.width, 0, 1)

    def column(forest):
        h = activity(forest.group, forest.band)
        pair = sign_pair(forest, h.shape[1])
        count = sum(components(h, f.edges) for f in pair) / len(pair)
        return factor * count / forest.mass

    # Start with chronological links within each velocity sign.
    n = basis.banks.shape[1]
    u = np.delete(np.arange(n - 1), n // 2 - 1)
    chain = np.column_stack((u, u + 1))
    mass = {}
    forests = []
    for g, bank in enumerate(basis.banks):
        for j, threshold in enumerate(lower):
            p = mass_matrix(bank, threshold, basis.width)
            mass[g, j] = p
            m = p.trace() - p[u, u + 1].sum()
            forests.append(Forest(g, j, chain, m))

    columns = np.column_stack([column(f) for f in forests])
    w = np.full(len(forests), 1.0 / len(forests))
    best_value, bound = np.inf, 0.0
    for iteration in range(max_updates + 1):
        w = _fit_weights(columns, loss, fixed, w)
        likelihood = fixed + columns @ w
        value = loss @ (1.0 / likelihood)
        if value < best_value:
            best_value = value
            best = (forests, w)
        gradient = loss / likelihood**2
        mean_score = gradient @ (columns @ w)
        largest = mean_score
        new = []
        for (g, j), p in mass.items():
            s = _scores(activity(g, j), gradient * factor)
            edges, normalizer, score = best_forest(s, p)
            largest = max(largest, score)
            if score > (1 + 0.5 * tolerance) * mean_score:
                new.append(Forest(g, j, edges, normalizer))

        # The free Gaussian mass factor is already included in the columns.
        bound = max(bound, value - (largest - mean_score))
        gap = (best_value - bound) / best_value
        if gap <= tolerance or not new or iteration == max_updates:
            break
        active = w > 1e-6
        forests = [f for f, use in zip(forests, active) if use] + new
        columns = np.column_stack([columns[:, active]] + [column(f) for f in new])
        w = np.r_[w[active] / w[active].sum(), np.zeros(len(new))]

    forests, w = best
    active = w > 0
    fitted = Proposal(
        basis.banks, basis.levels, (basis.mean, basis.scale),
        (basis.nominal, basis.shifted),
        [f for f, use in zip(forests, active) if use], w[active],
    )
    return fitted, gap
