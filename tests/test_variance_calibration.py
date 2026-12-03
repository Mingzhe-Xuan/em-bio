import unittest

import numpy as np

from emfm.evaluation.calibration import estimate_trace_scale, scale_about_sample_mean


class VarianceCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.square = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])

    def test_global_scale_balances_conditions_instead_of_cell_numbers(self):
        repeated = np.tile(self.square, (2, 1))
        scale, record = estimate_trace_scale({0.: self.square, 1.: repeated},
                                             {0.: [2 * self.square] * 3, 1.: [repeated] * 3})
        self.assertAlmostEqual(scale**2, 104 / 272)
        self.assertEqual(len(record['training_conditions']), 2)

    def test_translation_preserved_and_covariance_scaled(self):
        values = self.square + [3, 7]
        calibrated = scale_about_sample_mean(values, .5)
        np.testing.assert_allclose(calibrated.mean(0), values.mean(0), atol=1e-12)
        np.testing.assert_allclose(np.cov(calibrated.T), .25 * np.cov(values.T), atol=1e-12)

    def test_invalid_groups_and_degenerate_predictions_refused(self):
        for observed, predicted in [({}, {}), ({0.: self.square}, {1.: [self.square] * 3}),
                                    ({0.: self.square}, {0.: [np.zeros_like(self.square)] * 3}),
                                    ({0.: self.square}, {0.: [self.square[:1]] * 3}),
                                    ({0.: self.square}, {0.: [self.square * np.nan] * 3})]:
            with self.assertRaises(ValueError):
                estimate_trace_scale(observed, predicted)
        with self.assertRaises(ValueError):
            scale_about_sample_mean(self.square, -1)
