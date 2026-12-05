"""Independent exact-outcome tests of two-cell distinct-read moment identities."""
from itertools import product
import unittest

import numpy as np
from scipy.stats import multinomial

from emfm.models.cell_pool import (PairMoments, two_cell_read_moments,
                                  recover_two_cell_parameters)


class PairMomentTests(unittest.TestCase):
    def test_three_types_three_reads_identify_arbitrary_count_law(self):
        phi = np.array([[.7, .1, .2], [.2, .7, .1], [.1, .2, .7]])
        states = np.array([[0, 0, 2], [0, 1, 1], [0, 2, 0],
                           [1, 0, 1], [1, 1, 0], [2, 0, 0]])
        omega = np.array([.15, .2, .1, .25, .1, .2])
        yields = np.array([2., 3., 1.])
        counts = np.array([n for n in product(range(4), repeat=3) if sum(n)==3])
        weights = np.zeros(len(counts))
        for n, probability in zip(states, omega):
            r = n*yields/np.sum(n*yields)
            weights += probability*multinomial.pmf(counts, n=3, p=phi@r)
        self.assertAlmostEqual(weights.sum(), 1., places=12)
        moments = two_cell_read_moments(counts, phi, weights=weights)
        recovered = recover_two_cell_parameters(moments)
        self.assertTrue(recovered.passed_population_moment_checks, recovered.violations)
        self.assertTrue(recovered.yield_graph_connected)
        np.testing.assert_allclose(recovered.cell_fractions, omega@states/2, atol=2e-12)
        np.testing.assert_allclose(recovered.count_probabilities, omega, atol=2e-12)
        np.testing.assert_allclose(recovered.relative_rna_yields, yields, atol=2e-12)
        self.assertLess(recovered.cycle_log_ratio_residual, 1e-12)

    def test_no_cooccurrence_leaves_relative_yield_unidentified(self):
        counts = [[3, 0], [0, 3]]
        moments = two_cell_read_moments(counts, np.eye(2), weights=[.3, .7])
        recovered = recover_two_cell_parameters(moments)
        self.assertTrue(recovered.passed_population_moment_checks)
        self.assertFalse(recovered.yield_graph_connected)
        self.assertIsNone(recovered.relative_rna_yields)
        np.testing.assert_allclose(recovered.cell_fractions, [.3, .7], atol=1e-12)

    def test_inconsistent_cycle_is_retained_as_a_model_failure(self):
        # Each edge separately resembles a valid two-cell component, but the
        # three implied yield ratios cannot arise from one shared yield vector.
        r = [np.array([.8, .2, 0.]), np.array([0., .8, .2]), np.array([.2, 0., .8])]
        all_r = np.array([*np.eye(3), *r])
        omega = np.array([.2, .2, .2, .1, .1, .2])
        first = omega@all_r
        second = np.einsum('n,ni,nj->ij', omega, all_r, all_r)
        third = np.einsum('n,ni,nj,nk->ijk', omega, all_r, all_r, all_r)
        recovered = recover_two_cell_parameters(PairMoments(first, second, third, 1.))
        self.assertFalse(recovered.passed_population_moment_checks)
        self.assertIn('inconsistent shared-yield graph cycles', recovered.violations)
        self.assertGreater(recovered.cycle_log_ratio_residual, .1)
        self.assertIsNone(recovered.relative_rna_yields)

    def test_rank_pool_size_and_depth_contracts(self):
        for counts, phi, size in [([[1, 1]], np.eye(2), 2),
                                  ([[1, 2]], np.eye(2), 3),
                                  ([[1, 2]], [[.5, .5], [.5, .5]], 2)]:
            with self.assertRaises(ValueError):
                two_cell_read_moments(counts, phi, size)


if __name__ == '__main__':
    unittest.main()
