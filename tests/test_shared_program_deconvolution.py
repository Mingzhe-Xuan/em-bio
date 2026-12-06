import unittest

import numpy as np
from emfm.models.count_mixture import fit_count_mixture
from emfm.models.shared_program_deconvolution import ProgramReference, PreparedProgramMixture, ProgramFitSettings, fit_program_mixture, information_diagnostic
from emfm.models.shared_program_deconvolution.fit import _response_m_step


def references(family='log_linear'):
    base = np.array([[.55, .05], [.05, .55], [.2, .2], [.2, .2]])
    beta = np.array([[1.2, .6], [0., .4], [1.5, 1.5], [-1.5, -1.5]])
    changed = base*np.exp(beta)
    changed /= changed.sum(axis=0)
    return ProgramReference(base, changed, family=family)


class SharedProgramTests(unittest.TestCase):
    def test_concave_response_M_step_dominates_independent_dense_grid(self):
        for family in ('log_linear', 'shared_convex'):
            model = PreparedProgramMixture([10, 5, 8, 3], references(family))
            allocation = model.relative[:, None]*model.evaluate([.4, .6], .2)['responsibilities']
            response, _, _ = _response_m_step(model, allocation, .2, ProgramFitSettings())
            optimum = float(np.sum(allocation*model.reference.evaluate(response)[0]))
            for trial in np.linspace(0, 1, 101):
                log_phi, _, curvature = model.reference.evaluate(trial)
                self.assertLessEqual(float(np.sum(allocation*curvature)), 1e-12)
                self.assertGreaterEqual(optimum+1e-11, float(np.sum(allocation*log_phi)))

    def test_flat_program_retains_response_and_flags_state_nonidentification(self):
        reference = references()
        flat = ProgramReference(reference.baseline, reference.baseline)
        fit = fit_program_mixture(PreparedProgramMixture([12, 8, 3, 4], flat), initial_response=.7)
        self.assertTrue(fit['converged'])
        self.assertEqual(fit['response'], .7)
        self.assertEqual(set(fit['response_m_steps']), {'flat_Q_retain_previous'})
        self.assertFalse(fit['information']['interior_tangent_full_rank'])

    def test_both_response_families_reproduce_paired_endpoints(self):
        for family in ('log_linear', 'shared_convex'):
            reference = references(family)
            np.testing.assert_allclose(np.exp(reference.evaluate(0.)[0]), reference.baseline, atol=1e-14)
            np.testing.assert_allclose(np.exp(reference.evaluate(1.)[0]), reference.stimulated, atol=1e-14)

    def test_simplex_and_response_scores_match_finite_differences(self):
        for family in ('log_linear', 'shared_convex'):
            model = PreparedProgramMixture([8, 2, 7, 3], references(family))
            theta, response, step = np.array([.3, .7]), .4, 1e-6
            answer = model.evaluate(theta, response)
            direction = np.array([1., -1.])
            finite_theta = (model.evaluate(theta+step*direction, response)['negative_log_score_per_read']-model.evaluate(theta-step*direction, response)['negative_log_score_per_read'])/(2*step)
            finite_response = (model.evaluate(theta, response+step)['negative_log_score_per_read']-model.evaluate(theta, response-step)['negative_log_score_per_read'])/(2*step)
            self.assertAlmostEqual(finite_theta, answer['gradient_weights'] @ direction, places=8)
            self.assertAlmostEqual(finite_response, answer['gradient_response'], places=8)

    def test_EM_monotonicity_and_direct_agreement_on_identifiable_tiny_example(self):
        for family in ('log_linear', 'shared_convex'):
            reference = references(family)
            probability = np.exp(reference.evaluate(.6)[0]) @ np.array([.25, .75])
            counts = np.rint(200000*probability)
            model = PreparedProgramMixture(counts, reference)
            results = []
            for solver in ('em', 'direct'):
                fit = fit_program_mixture(model, solver=solver, initial_response=.2)
                self.assertTrue(fit['converged'], (family, solver, fit['composition_frank_wolfe_gap'], fit['projected_response_score']))
                self.assertTrue(np.all(np.diff(fit['objective_history_per_read']) <= 1e-10))
                self.assertAlmostEqual(fit['weights'][0], .25, delta=.002)
                self.assertAlmostEqual(fit['response'], .6, delta=.002)
                self.assertTrue(fit['information']['interior_tangent_full_rank'])
                results.append(fit)
            np.testing.assert_allclose(results[0]['weights'], results[1]['weights'], atol=1e-5)
            self.assertAlmostEqual(results[0]['negative_log_score_per_read'], results[1]['negative_log_score_per_read'], places=9)

    def test_fixed_response_reduces_to_original_count_model(self):
        reference = references()
        for response in (0., 1.):
            profile = np.exp(reference.evaluate(response)[0])
            counts = [31, 42, 18, 9]
            original = fit_count_mixture(counts, profile, solver='slsqp', max_iter=2000, tol=1e-12)
            fit = fit_program_mixture(PreparedProgramMixture(counts, reference), settings=ProgramFitSettings(response_bounds=(response, response)))
            self.assertTrue(fit['converged'])
            np.testing.assert_allclose(fit['weights'], original['weights'], atol=1e-5)
            self.assertEqual(set(fit['response_m_steps']), {'fixed'})

    def test_two_gene_activation_composition_counterexample_is_rank_deficient(self):
        baseline = np.array([[.8, .2], [.2, .8]])
        changed = baseline*np.exp([[1.], [-1.]])
        changed /= changed.sum(axis=0)
        reference = ProgramReference(baseline, changed)
        first = np.exp(reference.evaluate(0.)[0]) @ [.5, .5]
        other = np.exp(reference.evaluate(.5)[0])
        alternative = (first[0]-other[0, 1])/(other[0, 0]-other[0, 1])
        self.assertGreater(abs(alternative-.5), .1)
        np.testing.assert_allclose(other @ [alternative, 1-alternative], first, atol=1e-14)
        info = information_diagnostic(PreparedProgramMixture([50, 50], reference), [.5, .5], 0.)
        self.assertFalse(info['interior_tangent_full_rank'])
        self.assertEqual(info['tangent_rank'], 1)
        self.assertLess(info['response_information_after_composition_projection'], 1e-20)

    def test_invalid_reference_bounds_and_fractional_objective_flag(self):
        with self.assertRaises(ValueError):
            ProgramReference([[1., 0.]], [[1., 1.]])
        reference = references('shared_convex')
        with self.assertRaises(ValueError):
            fit_program_mixture(PreparedProgramMixture([1, 2, 3, 4], reference), settings=ProgramFitSettings(response_bounds=(-1., 1.)))
        fit = fit_program_mixture(PreparedProgramMixture([3.5, 5.2, 6., 7.], references()), settings=ProgramFitSettings(response_bounds=(0., 0.)))
        self.assertFalse(fit['integer_counts_input'])
        self.assertEqual(fit['objective_kind'], 'weighted_log_score_not_exact_count_likelihood')


if __name__ == '__main__':
    unittest.main()
