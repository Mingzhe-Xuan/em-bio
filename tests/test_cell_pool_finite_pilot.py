"""Tiny fixtures only: independent likelihood checks, safeguards and data roles."""
import copy
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from scipy.stats import binom

from emfm.models.cell_pool import (CellPoolSettings, DiscreteCellLoads,
                                   cell_load_expectation_step, fit_cell_pool_em)
from emfm.evaluation.cell_pool.simulation import sample_pairs, repeated_row_weights
from emfm.evaluation.cell_pool.direct import PairLikelihood, fit_direct_pairs
from emfm.evaluation.cell_pool.pilot import fit_variant, evaluate_fitted


PHI = np.array([[.85, .2], [.15, .8]])
LOADS = DiscreteCellLoads(((.25, 1.75), (1.,)), ((.5, .5), (1.,)))


class FinitePoolTests(unittest.TestCase):
    def test_finite_draws_conserve_cells_reads_and_load_law(self):
        sample = sample_pairs(np.random.default_rng(9), 4, 12, PHI, [4, 1], [0, 1, 0], LOADS)
        repeat = sample_pairs(np.random.default_rng(9), 4, 12, PHI, [4, 1], [0, 1, 0], LOADS)
        np.testing.assert_array_equal(sample.counts, repeat.counts)
        np.testing.assert_array_equal(sample.type_counts, np.ones((4, 2)))
        np.testing.assert_array_equal(sample.counts.sum(axis=1), [12]*4)
        self.assertTrue(np.isin(sample.cell_rna_loads[:, 0], [1., 7.]).all())
        np.testing.assert_array_equal(sample.cell_rna_loads[:, 1], [1.]*4)
        with self.assertRaises(ValueError):
            sample_pairs(np.random.default_rng(9), 4, 12, PHI, [4, 1], [.1, .2, .1], LOADS)

    def test_independent_binomial_likelihood_matches_latent_enumeration_and_gradient(self):
        counts = np.array([[0, 5], [2, 3], [5, 0]])
        weights = np.array([2., 3., 1.])
        for prior, theta in [('multinomial', [.3, np.log(4)]),
                             ('unrestricted', [.56, .28, np.log(4)])]:
            independent = PairLikelihood(counts, PHI, LOADS, weights=weights, prior=prior)
            ll, gradient = independent.loglik_gradient(theta)
            p = .3
            stats = cell_load_expectation_step(counts, PHI, 2, [p, 1-p], [theta[-1], 0],
                      load_distribution=LOADS, weights=weights,
                      settings=CellPoolSettings(rna_yield_variation='cell_specific', cell_count_prior=prior),
                      count_probabilities=[.56, .28, .16] if prior == 'unrestricted' else None)
            self.assertAlmostEqual(ll, stats.log_likelihood, places=11)
            numerical = []
            for j in range(len(theta)):
                delta = np.zeros(len(theta)); delta[j] = 1e-6
                numerical.append((independent.loglik_gradient(np.asarray(theta)+delta)[0]
                                  -independent.loglik_gradient(np.asarray(theta)-delta)[0])/2e-6)
            np.testing.assert_allclose(gradient, numerical, atol=1e-7, rtol=1e-7)

    def test_lossless_histogram_preserves_one_em_update_and_full_likelihood(self):
        expanded = np.array([[1, 3], [1, 3], [3, 1], [0, 4]])
        compressed, weights = repeated_row_weights(expanded, compress=True)
        settings = CellPoolSettings(rna_yield_variation='cell_specific', cell_count_prior='unrestricted')
        first = fit_cell_pool_em(expanded, PHI, 2, settings=settings, load_distribution=LOADS, max_iterations=1)
        second = fit_cell_pool_em(compressed, PHI, 2, settings=settings, load_distribution=LOADS,
                                  max_iterations=1, weights=weights)
        np.testing.assert_allclose(first.cell_fractions, second.cell_fractions, atol=1e-12)
        np.testing.assert_allclose(first.relative_rna_yields, second.relative_rna_yields, atol=1e-11)
        np.testing.assert_allclose(first.log_likelihood_trace, second.log_likelihood_trace, atol=1e-11)
        np.testing.assert_allclose(first.count_probabilities_by_size[2], second.count_probabilities_by_size[2], atol=1e-12)
        raw, raw_weights = repeated_row_weights(expanded, compress=False)
        np.testing.assert_array_equal(raw, expanded)
        np.testing.assert_array_equal(raw_weights, np.ones(4))

    def test_direct_observed_optimization_improves_likelihood_with_feasible_parameters(self):
        fit = fit_direct_pairs([[0, 4], [1, 3], [2, 2], [4, 0]], PHI, LOADS,
                                weights=[4, 3, 2, 1], max_iterations=100)
        self.assertGreaterEqual(fit['log_likelihood'], fit['initial_log_likelihood']-1e-10)
        self.assertTrue(fit['feasible'])
        self.assertTrue(fit['converged'])
        self.assertAlmostEqual(sum(fit['count_probabilities']), 1.)
        self.assertTrue(all(x >= 0 for x in fit['count_probabilities']))

    def test_infeasible_moments_return_failure_without_uniform_fallback(self):
        root = Path(__file__).resolve().parents[1]
        protocol = json.loads((root/'configs/cell-pool-finite-pilot-v1.json').read_text())
        variant = next(v for v in protocol['variants'] if v['method'] == 'moment')
        row = fit_variant([[3, 0], [0, 3]], np.eye(2), LOADS, variant, protocol['options'])
        self.assertEqual(row['status'], 'no_feasible_candidate')
        self.assertIsNone(row['selected_index'])
        self.assertFalse(row['candidates'])
        self.assertIsNotNone(row['root_report']['failure'])

    def test_query_and_truth_only_attach_metrics_after_training_selection(self):
        self.assertNotIn('true_fraction', inspect.signature(fit_variant).parameters)
        self.assertNotIn('query_counts', inspect.signature(fit_variant).parameters)
        row = {'selected_index': 0, 'status': 'ok', 'settings': CellPoolSettings().to_dict(),
               'candidates': [{'cell_fractions': [.2, .8], 'relative_rna_yields': [4., 1.],
                               'count_probabilities': [.64, .32, .04], 'converged': False,
                               'iterations': 1, 'yield_on_numerical_bound': False}]}
        before = copy.deepcopy(row)
        first = evaluate_fitted(row, [[0, 5]], PHI, LOADS, .2)
        second = evaluate_fitted(row, [[5, 0]], PHI, LOADS, .9)
        self.assertEqual(row, before)
        self.assertEqual(first['selected_index'], second['selected_index'])
        self.assertEqual(first['candidates'], second['candidates'])
        self.assertNotEqual(first['metrics']['query_loglik_per_pool'], second['metrics']['query_loglik_per_pool'])
        self.assertNotEqual(first['metrics']['A_fraction_error'], second['metrics']['A_fraction_error'])
        self.assertFalse(first['metrics']['converged'])

    def test_multiple_physical_solutions_remain_ambiguous_without_truth_selection(self):
        root = Path(__file__).resolve().parents[1]
        protocol = json.loads((root/'configs/cell-pool-finite-pilot-v1.json').read_text())
        options = copy.deepcopy(protocol['options']); options['em']['max_iterations'] = 1
        extreme = DiscreteCellLoads(((.01, 1.99), (1.,)), ((.5, .5), (1.,)))
        a = 1/np.sqrt(.01*1.99)
        shares = np.r_[0., a*np.array([.01, 1.99])/(a*np.array([.01, 1.99])+1), 1.]
        q = .2+.65*shares
        y = np.arange(4)
        frequency = binom.pmf(y[:, None], 3, q)@np.array([.3, .2, .2, .3])
        variant = next(v for v in protocol['variants'] if v['id'] == 'calibrated-free-moment-em')
        row = fit_variant(np.c_[y, 3-y], PHI, extreme, variant, options, weights=frequency)
        self.assertEqual(row['status'], 'ambiguous')
        self.assertIsNone(row['selected_index'])
        self.assertGreaterEqual(len(row['candidates']), 3)
        self.assertGreaterEqual(len(row['training_equivalent_indices']), 3)

    def test_sampled_batch_refuses_non_slurm_execution(self):
        root = Path(__file__).resolve().parents[1]
        env = os.environ.copy(); env.pop('SLURM_JOB_ID', None); env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        result = subprocess.run([sys.executable, str(root/'scripts/run_cell_pool_finite_pilot.py'),
                    '--storage-root', str(root), '--run-id', 'guard-must-not-run', '--expected-source', '0'*40],
                    capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn('require Slurm', result.stderr)


if __name__ == '__main__':
    unittest.main()
