"""Numerical checks for the graph search, sampling law and nested corrections."""

import unittest
from itertools import combinations

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from forest import average_overlap, best_forest, components, orient
from refinement import refine
from sampling import Proposal


class ForestTests(unittest.TestCase):
    def test_search_against_enumeration(self):
        masses = np.array([[0.2, 0.08, 0.10], [0.08, 0.3, 0.09], [0.10, 0.09, 0.3]])
        scores = np.array([[2.0, 0.2, 1.8], [0.2, 3.0, 0.4], [1.8, 0.4, 2.5]])
        pairs = list(combinations(range(3), 2))
        ratios = []
        for k in range(3):
            for subset in combinations(pairs, k):
                def value(matrix):
                    return matrix.trace() - sum(matrix[u, v] for u, v in subset)
                ratios.append(value(scores) / value(masses))
        edges, _, optimum = best_forest(scores, masses)
        self.assertAlmostEqual(optimum, max(ratios))
        self.assertEqual(len(edges), 2)
        self.assertFalse(any(set(edge) == {0, 2} for edge in edges))

    def test_components_and_entries(self):
        edges = np.array([[1, 0], [2, 1], [3, 1]])
        parent = orient(5, edges)
        active = (np.arange(32)[:, None] >> np.arange(5)) & 1
        entries = active * ((parent < 0) | (active[:, parent] == 0))
        np.testing.assert_array_equal(components(active, edges), entries.sum(axis=1))
        with self.assertRaises(ValueError):
            orient(5, np.vstack((edges, [0, 2])))

    def test_independent_gaussian_pair(self):
        p = average_overlap(0.0, 1.5, 0.3)
        expected = quad(lambda c: ndtr(-c)**2, 1.5, 1.8)[0] / 0.3
        self.assertAlmostEqual(p, expected, places=13)

    def test_symmetry_and_support(self):
        proposal = Proposal.load()
        x, w = proposal.draw(256, np.random.default_rng(31))
        x[:, 3:] *= -1
        np.testing.assert_allclose(w * proposal.likelihood(x), 1.0, rtol=1e-10)
        self.assertTrue(np.all((w > 0) & (w <= 1 / proposal.nominal)))

    def test_exact_predictor(self):
        z = np.linspace(0, 1, 500)[:, None]
        limits = np.array([0.6, 0.8])
        def predictor(rows, level):
            return rows[:, 0], rows[:, 0]
        result = refine(z, np.ones(len(z)), 15, predictor, limits,
                        [500, 100, 20], [0.2, 0.1])
        np.testing.assert_allclose(result["probability"], [0.4, 0.2])
        np.testing.assert_array_equal(result["terms"][1:], 0)
        self.assertEqual(len(set(result["selected"])), 20)


if __name__ == "__main__":
    unittest.main()
