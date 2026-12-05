from fractions import Fraction as F
from itertools import permutations
import math
import unittest

import numpy as np
from scipy.stats import binom

from emfm.models.cell_pool.fourth_moments import two_cell_fourth_moments


class FourthReadTests(unittest.TestCase):
    def test_exact_three_read_impostor_and_fourth_order_separation(self):
        omega = [F(16, 25), F(8, 25), F(1, 25)]
        support = [F(0), F(1, 2), F(7, 8), F(1)]
        weights = [omega[0], omega[1]/2, omega[1]/2, omega[2]]
        m = [sum(w*r**j for w, r in zip(weights, support)) for j in range(1, 5)]
        r = (m[1]-m[2])/(m[0]-m[1])
        wm = (m[0]-m[1])/(r*(1-r)); wa = m[0]-wm*r
        other_support, other_weights = [F(0), r, F(1)], [1-wm-wa, wm, wa]
        def distribution(depth, support, weights):
            return [math.comb(depth,y)*sum(w*r**y*(1-r)**(depth-y) for r,w in zip(support,weights)) for y in range(depth+1)]
        self.assertEqual(distribution(3, support, weights), distribution(3, other_support, other_weights))
        self.assertNotEqual(wa+wm/2, F(1, 5))
        self.assertNotEqual(distribution(4, support, weights), distribution(4, other_support, other_weights))
        y = np.arange(5)
        counts = np.c_[y, 4-y]
        population = np.array(list(map(float, distribution(4, support, weights))))
        got = two_cell_fourth_moments(counts, np.eye(2), weights=population)
        self.assertAlmostEqual(got.pair_weighted_rna_share_variance[0, 1], float(F(63, 2116)), places=12)

    def test_fourth_statistic_matches_explicit_distinct_read_products(self):
        phi = np.array([[.8, .2], [.2, .8]])
        inverse = np.linalg.inv(phi)
        genes = [0, 0, 1, 1]
        expected = sum(inverse[0,genes[a]]*inverse[0,genes[b]]*inverse[0,genes[c]]*inverse[1,genes[d]]
                       for a,b,c,d in permutations(range(4),4))/24
        actual = two_cell_fourth_moments([[2, 2]], phi).third_power_cross_moment[0, 1]
        self.assertAlmostEqual(actual, expected, places=12)

    def test_shared_yield_variance_zero_and_depth_gate(self):
        y = np.arange(7); counts = np.c_[y, 6-y]
        weights = binom.pmf(y[:,None], 6, np.array([0., .8, 1.]))@np.array([.64,.32,.04])
        got = two_cell_fourth_moments(counts, np.eye(2), weights=weights)
        self.assertAlmostEqual(got.pair_weighted_rna_share_variance[0,1], 0., places=12)
        with self.assertRaises(ValueError):
            two_cell_fourth_moments([[1,2]], np.eye(2))
