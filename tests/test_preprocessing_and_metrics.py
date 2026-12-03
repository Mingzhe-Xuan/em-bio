import unittest

import numpy as np
from scipy.sparse import csr_matrix

from emfm.data.preprocessing import TrainingRepresentation
from emfm.evaluation.distributions import sliced_wasserstein, centered_sliced_wasserstein
from emfm.models.empirical import EmpiricalDose


class PreprocessingTests(unittest.TestCase):
    def test_test_only_gene_cannot_enter_training_representation(self):
        training = csr_matrix([[10, 2, 0], [2, 10, 0], [8, 4, 0], [4, 8, 0], [9, 3, 0], [3, 9, 0]])
        representation = TrainingRepresentation(genes=2, dimensions=1, min_detected=1).fit(training)
        self.assertNotIn(2, representation.feature_indices_)
        mean_before = representation.pca_.mean_.copy()
        representation.transform(csr_matrix([[1, 1, 1000000]]))
        np.testing.assert_array_equal(representation.pca_.mean_, mean_before)
        self.assertNotIn(2, representation.feature_indices_)

    def test_empirical_interpolation_preserves_two_observed_modes(self):
        model = EmpiricalDose().fit([0., 0., 8., 8.], np.array([[-3.], [-3.], [3.], [3.]]))
        samples = model.sample(2., 500, seed=0)
        self.assertTrue(np.all(np.abs(samples) == 3))
        self.assertLess(abs(samples.mean()), 0.4)

    def test_projected_distance_detects_distribution_change_with_same_mean(self):
        mixed = np.asarray([[-1.], [1.]])
        constant = np.asarray([[0.], [0.]])
        self.assertAlmostEqual(sliced_wasserstein(mixed, mixed), 0.)
        self.assertGreater(sliced_wasserstein(mixed, constant), 0.9)

    def test_centered_distance_separates_translation_from_shape(self):
        observed = np.array([[-2., 1.], [0., -1.], [2., 0.]])
        translated = observed + [12., -7.]
        self.assertGreater(sliced_wasserstein(observed, translated), 1.)
        self.assertLess(centered_sliced_wasserstein(observed, translated), 1e-12)
        self.assertGreater(centered_sliced_wasserstein(observed, 2 * observed), 0.1)

    def test_centered_distance_rejects_invalid_samples(self):
        for other in [[], [[np.nan]], [[1., 2.]]]:
            with self.subTest(other=other), self.assertRaises(ValueError):
                centered_sliced_wasserstein([[1.], [2.]], other)


if __name__ == "__main__":
    unittest.main()
