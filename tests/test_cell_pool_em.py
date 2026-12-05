"""Tiny exact synthetic checks for a biological observation-model hypothesis."""
from fractions import Fraction as F
import math
import unittest

import numpy as np
from scipy.stats import binom

from emfm.models.cell_pool import (ASSUMPTION_OPTIONS, CellPoolSettings,
                                  expectation_step, fit_cell_pool_em)
from emfm.models.cell_pool.em import _yield_q_negative
from emfm.models.count_mixture import fit_count_mixture


def pair_population(p=.2, a=4., depth=6, phi=None, omega=None):
    phi = np.eye(2) if phi is None else np.asarray(phi)
    y = np.arange(depth+1)
    r = np.array([0., a/(a+1), 1.])
    q = phi[0, 1]+(phi[0, 0]-phi[0, 1])*r
    prior = np.array([(1-p)**2, 2*p*(1-p), p*p] if omega is None else omega)
    weights = binom.pmf(y[:, None], depth, q[None, :])@prior
    return np.c_[y, depth-y], phi, weights


class CellPoolEMTests(unittest.TestCase):
    def test_exact_population_identification_from_three_moments(self):
        p, a = F(1, 5), F(4)
        r = a/(a+1)
        moments = [p*p+2*p*(1-p)*r**j for j in (1, 2, 3)]
        r_recovered = (moments[1]-moments[2])/(moments[0]-moments[1])
        mixed = (moments[0]-moments[1])/(r_recovered*(1-r_recovered))
        pure_A = moments[0]-mixed*r_recovered
        self.assertEqual(r_recovered/(1-r_recovered), a)
        self.assertEqual(pure_A, p*p)
        self.assertEqual(mixed, 2*p*(1-p))
        # Same pooled first moment can conceal different cell fractions/yields.
        other_p = moments[0]
        other_second = other_p*other_p+2*other_p*(1-other_p)*F(1, 2)**2
        self.assertEqual(other_p, F(37, 125))
        self.assertNotEqual(other_second, moments[1])

    def test_latent_conservation_and_rna_yield_gauge(self):
        counts, phi, weights = pair_population()
        stats = expectation_step(counts, phi, 2, [.2, .8], [math.log(4), 0], weights=weights)
        shifted = expectation_step(counts, phi, 2, [.2, .8], [math.log(4)+7, 7], weights=weights)
        np.testing.assert_allclose(stats.expected_cells.sum(axis=1), 2, atol=1e-12)
        np.testing.assert_allclose(stats.expected_reads.sum(axis=1), counts.sum(axis=1), atol=1e-12)
        np.testing.assert_allclose(weights@stats.expected_cells, [.4, 1.6], atol=1e-12)
        np.testing.assert_allclose(stats.expected_cells, shifted.expected_cells, atol=1e-12)
        self.assertAlmostEqual(stats.log_likelihood, shifted.log_likelihood, places=12)
        for posterior in stats.posterior_by_pool:
            self.assertAlmostEqual(posterior.sum(), 1., places=12)

    def test_three_type_label_permutation_and_concavity(self):
        phi = np.array([[.7, .1, .2], [.2, .7, .1], [.1, .2, .7]])
        counts = np.array([[1, 2, 3], [3, 2, 1]])
        p, alpha = np.array([.2, .3, .5]), np.array([math.log(2), math.log(3), 0.])
        stats = expectation_step(counts, phi, 2, p, alpha)
        order = [2, 0, 1]
        other = expectation_step(counts, phi[:, order], 2, p[order], alpha[order])
        self.assertAlmostEqual(stats.log_likelihood, other.log_likelihood, places=12)
        np.testing.assert_allclose(stats.expected_cells[:, order], other.expected_cells, atol=1e-12)
        np.testing.assert_allclose(stats.expected_reads[:, order], other.expected_reads, atol=1e-12)
        np.testing.assert_allclose(stats.expected_cells.sum(axis=1), 2., atol=1e-12)
        np.testing.assert_allclose(stats.expected_reads.sum(axis=1), 6., atol=1e-12)
        reads = stats.expected_reads.sum(axis=0)
        center, direction = np.array([.2, -.3]), np.array([.4, .7])
        q = lambda v: _yield_q_negative(v, stats, reads)[0]
        self.assertLessEqual(q(center), (q(center-direction)+q(center+direction))/2+1e-12)

    def test_em_recovers_population_and_monotone_likelihood(self):
        counts, phi, weights = pair_population()
        fit = fit_cell_pool_em(counts, phi, 2, weights=weights,
                               initial_cell_fractions=[.45, .55],
                               initial_log_yields=[math.log(.7), 0])
        self.assertTrue(fit.converged)
        np.testing.assert_allclose(fit.cell_fractions, [.2, .8], atol=3e-5)
        np.testing.assert_allclose(fit.relative_rna_yields, [4, 1], atol=3e-4)
        self.assertGreaterEqual(min(np.diff(fit.log_likelihood_trace)), -1e-11)
        self.assertFalse(fit.yield_on_numerical_bound)

    def test_overlapping_reference_recovery(self):
        counts, phi, weights = pair_population(.3, 2., 12, [[.85, .2], [.15, .8]])
        fit = fit_cell_pool_em(counts, phi, 2, weights=weights,
                               initial_cell_fractions=[.6, .4])
        np.testing.assert_allclose(fit.cell_fractions, [.3, .7], atol=8e-5)
        np.testing.assert_allclose(fit.relative_rna_yields, [2, 1], atol=8e-4)
        self.assertTrue(fit.converged)

    def test_one_cell_pool_has_no_yield_information(self):
        counts, phi, weights = [[0, 6], [6, 0]], np.eye(2), [.8, .2]
        first = fit_cell_pool_em(counts, phi, 1, weights=weights,
                                 initial_log_yields=[math.log(3), 0])
        second = fit_cell_pool_em(counts, phi, 1, weights=weights,
                                  initial_log_yields=[math.log(.25), 0])
        np.testing.assert_allclose(first.cell_fractions, [.2, .8], atol=1e-12)
        np.testing.assert_allclose(first.cell_fractions, second.cell_fractions, atol=1e-12)
        self.assertAlmostEqual(first.log_likelihood_trace[-1], second.log_likelihood_trace[-1], places=12)
        self.assertAlmostEqual(first.relative_rna_yields[0], 3., places=10)
        self.assertAlmostEqual(second.relative_rna_yields[0], .25, places=10)

    def test_yield_m_step_is_convex_negative_q(self):
        counts, phi, weights = pair_population()
        stats = expectation_step(counts, phi, 2, [.4, .6], [0., 0.], weights=weights)
        reads = np.asarray(weights)@stats.expected_reads
        q = lambda v: _yield_q_negative(np.array([v]), stats, reads)[0]
        for mid in (-1., 0., 1.):
            self.assertLessEqual(q(mid), .5*(q(mid-.5)+q(mid+.5))+1e-12)
        h = 1e-5
        expected = (q(.4+h)-q(.4-h))/(2*h)
        actual = _yield_q_negative(np.array([.4]), stats, reads)[1][0]
        self.assertAlmostEqual(actual, expected, places=8)

    def test_exact_likelihood_and_depth_one_ambiguity(self):
        counts, phi, weights = pair_population()
        stats = expectation_step(counts, phi, 2, [.2, .8], [math.log(4), 0], weights=weights)
        self.assertAlmostEqual(stats.log_likelihood, float(weights@np.log(weights)), places=12)
        one, phi, weights_one = pair_population(depth=1)
        other = expectation_step(one, phi, 2, [.296, .704], [0, 0], weights=weights_one)
        true = expectation_step(one, phi, 2, [.2, .8], [math.log(4), 0], weights=weights_one)
        self.assertAlmostEqual(true.log_likelihood, other.log_likelihood, places=12)

    def test_invalid_inputs_and_enumeration_limit(self):
        counts, phi, _ = pair_population()
        for bad in (0, 1.5, np.nan):
            with self.assertRaises(ValueError):
                fit_cell_pool_em(counts, phi, bad)
        with self.assertRaisesRegex(ValueError, 'enumeration'):
            fit_cell_pool_em(counts, phi, 100, max_states=10)
        with self.assertRaisesRegex(ValueError, 'normalized'):
            fit_cell_pool_em(counts, phi*2, 2)
        with self.assertRaisesRegex(ValueError, 'integers'):
            fit_cell_pool_em(counts+.1, phi, 2)
        with self.assertRaisesRegex(ValueError, 'zero probability'):
            fit_cell_pool_em([[1, 1]], [[1, 1], [0, 0]], 2)

    def test_independent_yield_switch_and_original_mean_baseline(self):
        counts, phi, weights = pair_population(phi=[[.85, .2], [.15, .8]])
        fixed = fit_cell_pool_em(counts, phi, 2, weights=weights,
                                 settings=CellPoolSettings(learn_rna_yields=False))
        np.testing.assert_array_equal(fixed.relative_rna_yields, [1., 1.])
        mean = fit_cell_pool_em(counts, phi, 2, weights=weights,
                                settings=CellPoolSettings(observation_model='mean_only', learn_rna_yields=False))
        original = fit_count_mixture(weights@counts, phi, max_iter=2000, tol=1e-10)
        np.testing.assert_array_equal(mean.cell_fractions, original['weights'])
        self.assertEqual(mean.iterations, original['iterations'])
        self.assertEqual(mean.settings['observation_model'], 'mean_only')
        with self.assertRaisesRegex(ValueError, 'unidentifiable'):
            fit_cell_pool_em(counts, phi, 2, settings=CellPoolSettings(observation_model='mean_only'))

    def test_oracle_yield_separates_finite_pool_normalization_from_large_bulk(self):
        counts, phi, weights = pair_population(phi=[[.85, .2], [.15, .8]])
        finite = fit_cell_pool_em(counts, phi, 2, weights=weights,
                                  initial_log_yields=[math.log(4), 0],
                                  settings=CellPoolSettings(learn_rna_yields=False))
        mean = fit_cell_pool_em(counts, phi, 2, weights=weights,
                                initial_log_yields=[math.log(4), 0],
                                settings=CellPoolSettings(observation_model='mean_only', learn_rna_yields=False))
        np.testing.assert_allclose(finite.cell_fractions, [.2, .8], atol=2e-5)
        pooled_rna_mean = .2**2+2*.2*.8*(4/5)
        expected_mean_control = pooled_rna_mean/(4*(1-pooled_rna_mean)+pooled_rna_mean)
        self.assertAlmostEqual(mean.cell_fractions[0], expected_mean_control, places=8)
        self.assertGreater(abs(mean.cell_fractions[0]-.2), .05)

    def test_non_iid_cells_counterexample_and_free_count_recovery(self):
        omega = np.array([.56, .28, .16])
        counts, phi, weights = pair_population(a=4., depth=12, omega=omega)
        iid = fit_cell_pool_em(counts, phi, 2, weights=weights)
        free = fit_cell_pool_em(counts, phi, 2, weights=weights,
                                settings=CellPoolSettings(cell_count_prior='unrestricted'))
        np.testing.assert_allclose(free.cell_fractions, [.3, .7], atol=5e-5)
        np.testing.assert_allclose(free.relative_rna_yields, [4, 1], atol=4e-4)
        np.testing.assert_allclose(free.count_probabilities_by_size[2], omega, atol=5e-5)
        entropy_loglik = float(weights@np.log(weights))
        self.assertAlmostEqual(free.log_likelihood_trace[-1], entropy_loglik, places=8)
        self.assertGreater(entropy_loglik-iid.log_likelihood_trace[-1], 1e-4)
        self.assertGreaterEqual(min(np.diff(free.log_likelihood_trace)), -1e-11)

    def test_depth_two_ambiguity_and_three_moment_free_prior_identification(self):
        r = F(4, 5); omega = [F(16, 25), F(8, 25), F(1, 25)]
        m1, m2, m3 = [omega[2]+omega[1]*r**j for j in (1, 2, 3)]
        other_r = F(3, 4)
        other_mid = (m1-m2)/(other_r*(1-other_r))
        other_pure_A = m1-other_mid*other_r
        other = [1-other_mid-other_pure_A, other_mid, other_pure_A]
        self.assertTrue(all(v>0 for v in other))
        self.assertEqual(other[2]+other[1]*other_r, m1)
        self.assertEqual(other[2]+other[1]*other_r**2, m2)
        self.assertNotEqual(other[2]+other[1]*other_r**3, m3)
        self.assertNotEqual(other[2]+other[1]/2, F(1, 5))
        recovered_r = (m2-m3)/(m1-m2)
        recovered_mid = (m1-m2)/(recovered_r*(1-recovered_r))
        recovered_pure = m1-recovered_mid*recovered_r
        self.assertEqual(recovered_pure+recovered_mid/2, F(1, 5))

    def test_explicit_registered_hypothesis_gates_and_prior_inputs(self):
        counts, phi, _ = pair_population()
        for name, options in ASSUMPTION_OPTIONS.items():
            for option, supported in options.items():
                if not supported:
                    with self.subTest(name=name, option=option):
                        with self.assertRaisesRegex(NotImplementedError, 'registered'):
                            fit_cell_pool_em(counts, phi, 2, settings=CellPoolSettings(**{name:option}))
        with self.assertRaises(ValueError):
            fit_cell_pool_em(counts, phi, 2, initial_count_probabilities=[.5, .4, .1])
        with self.assertRaises(ValueError):
            fit_cell_pool_em(counts, phi, 2, settings=CellPoolSettings(cell_count_prior='unrestricted'),
                             initial_count_probabilities=[.5, .4])
        with self.assertRaises(NotImplementedError):
            fit_cell_pool_em(counts, phi, [1]+[2]*(len(counts)-1),
                             settings=CellPoolSettings(cell_count_prior='unrestricted'))

    def test_all_implemented_config_ablations_run_and_retain_settings(self):
        import json
        from pathlib import Path
        config = json.loads((Path(__file__).resolve().parents[1]/'configs/cell-pool-hypotheses-v1.json').read_text())
        counts, phi, weights = pair_population(phi=[[.85, .2], [.15, .8]])
        self.assertEqual(len(config['implemented_variants']), 5)
        for variant in config['implemented_variants']:
            settings = CellPoolSettings(**(config['settings_defaults']|variant['overrides']))
            fit = fit_cell_pool_em(counts, phi, 2, weights=weights, settings=settings)
            self.assertEqual(fit.settings, settings.to_dict())
            self.assertTrue(np.isfinite(fit.log_likelihood_trace).all())


if __name__ == '__main__':
    unittest.main()
