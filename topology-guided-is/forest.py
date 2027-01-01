"""Excursion forests for a band of auxiliary response levels (Eqs. 28–32)."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.special import ndtr, owens_t


@dataclass(frozen=True)
class Forest:
    group: int
    band: int
    edges: np.ndarray
    mass: float


def average_overlap(rho, lower, width):
    """Average Pr(X > c, Y > c) for a Gaussian pair and uniform level c."""
    rho = np.clip(rho, -1.0, 1.0)
    a = np.sqrt((1.0 - rho) / np.maximum(1.0 + rho, 1e-16))
    s = np.hypot(1.0, a)

    def integral(c):
        p = np.maximum(ndtr(-c) - 2 * owens_t(c, a), 0.0)
        return c * p + np.sqrt(2 / np.pi) * (
            (a / s) * ndtr(-s * c) - np.exp(-0.5 * c**2) * ndtr(-a * c)
        )

    return np.maximum((integral(lower + width) - integral(lower)) / width, 0.0)


def mass_matrix(directions, lower, width):
    """Diagonal entries are vertex probabilities, off-diagonals are overlaps."""
    rho = directions @ directions.T
    np.fill_diagonal(rho, 1.0)
    return average_overlap(np.round(rho, 14), lower, width)


def orient(n, edges):
    """Orient every tree from its lowest numbered vertex. Roots have parent -1."""
    parent = np.full(n, -1, dtype=int)
    graph = csr_matrix((np.ones(len(edges)), edges.T.tolist()), shape=(n, n))
    seen = np.zeros(n, dtype=bool)
    for root in range(n):
        if not seen[root]:
            order, pred = breadth_first_order(graph, root, directed=False)
            parent[order[1:]] = pred[order[1:]]
            seen[order] = True
    if np.count_nonzero(parent >= 0) != len(edges):
        raise ValueError("The proposed edges must form a forest.")
    return parent


def components(activity, edges):
    """Band-averaged component count for each row of vertex activations."""
    u, v = edges.T
    return activity.sum(axis=1) - np.minimum(activity[:, u], activity[:, v]).sum(axis=1)


def sign_pair(forest, size):
    """A reversal of all harmonics exchanges the two halves of the phase grid."""
    edges = forest.edges
    other = (edges + size // 2) % size

    def unordered(e):
        return {tuple(pair) for pair in np.sort(e, axis=1)}

    if unordered(edges) == unordered(other):
        return (forest,)
    return (forest, Forest(forest.group, forest.band, other, forest.mass))


def best_forest(scores, masses, allowed=None, tolerance=1e-11):
    """Maximize Eq. (31) over forests. Return edges, normalizer and sensitivity.

    At a trial ratio tau, each edge contributes tau * P_uv - S_uv.
    Kruskal's algorithm on negated positive gains solves Eq. (32).
    """
    total_score, total_mass = np.trace(scores), np.trace(masses)
    if total_mass <= 0:
        raise ValueError("The response band has zero Gaussian activation mass.")
    ratio = total_score / total_mass
    for _ in range(100):
        gain = ratio * masses - scores
        if allowed is not None:
            gain = np.where(allowed, gain, 0.0)
        cost = csr_matrix(-np.tril(np.maximum(gain, 0), -1))
        tree = minimum_spanning_tree(cost).tocoo()
        u, v = tree.row, tree.col
        normalizer = total_mass - masses[u, v].sum()
        if normalizer <= 0:
            raise ArithmeticError("Nonpositive forest normalizer.")
        updated = (total_score - scores[u, v].sum()) / normalizer
        if abs(updated - ratio) <= tolerance * (1 + abs(ratio)):
            return np.column_stack((u, v)), normalizer, updated
        ratio = updated
    raise ArithmeticError("Forest ratio iteration did not converge.")
