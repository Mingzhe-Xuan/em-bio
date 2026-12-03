import unittest

import numpy as np

from emfm.evaluation.moments import covariance_diagnostics


class PredictionMomentTests(unittest.TestCase):
    def setUp(self):
        self.square = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])

    def test_analytic_scale_and_translation_separate_mean_from_dispersion(self):
        scaled = covariance_diagnostics(self.square, .5 * self.square)
        self.assertAlmostEqual(scaled['observed_covariance_trace'], 8 / 3)
        self.assertAlmostEqual(scaled['predicted_to_observed_trace_ratio'], .25)
        self.assertAlmostEqual(scaled['relative_covariance_frobenius_error'], .75)
        shifted = covariance_diagnostics(self.square, self.square + 10)
        self.assertAlmostEqual(shifted['predicted_to_observed_trace_ratio'], 1)
        self.assertAlmostEqual(shifted['covariance_frobenius_error'], 0)
        self.assertAlmostEqual(shifted['mean_rmse_latent'], 10)
        self.assertAlmostEqual(shifted['predicted_covariance_effective_rank'], 2)

    def test_collapsed_and_degenerate_reference_have_explicit_limits(self):
        collapsed = covariance_diagnostics(self.square, np.zeros((3, 2)))
        self.assertEqual(collapsed['predicted_to_observed_trace_ratio'], 0)
        self.assertEqual(collapsed['predicted_covariance_effective_rank'], 0)
        self.assertAlmostEqual(collapsed['relative_covariance_frobenius_error'], 1)
        degenerate = covariance_diagnostics(np.zeros((3, 2)), self.square)
        self.assertIsNone(degenerate['predicted_to_observed_trace_ratio'])
        self.assertIsNone(degenerate['relative_covariance_frobenius_error'])

    def test_nonfinite_or_insufficient_cells_refused(self):
        for values in (self.square[:1], self.square * np.nan, np.empty((0, 2))):
            with self.assertRaises(ValueError):
                covariance_diagnostics(self.square, values)
