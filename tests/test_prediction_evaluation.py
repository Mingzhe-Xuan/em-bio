import unittest

import numpy as np

from emfm.evaluation.prediction import evaluate_gene_predictions


class RNAForecastEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.genes = np.asarray([[1., 2.], [3., 4.], [2., 1.]])
        self.training = {"genes": self.genes, "feature_symbols": np.asarray(["B", "A"]),
                         "pca_mean": np.zeros(2), "pca_components": np.eye(2), "pca_variance": np.ones(2)}
        self.query = {"genes": self.genes, "pca_targets": self.genes}
        self.samples = np.stack([self.genes] * 3)

    def test_identical_clouds_have_zero_errors_and_draw_variability(self):
        result = evaluate_gene_predictions(self.samples, ["B", "A"], self.training, self.query)
        for value in result.values():
            self.assertAlmostEqual(value, 0., places=12)

    def test_gene_order_nonfinite_and_wrong_draw_count_refused(self):
        for samples, names in [(self.samples, ["A", "B"]), (self.samples * np.nan, ["B", "A"]),
                               (self.samples[:2], ["B", "A"])]:
            with self.subTest(names=names):
                with self.assertRaises(ValueError):
                    evaluate_gene_predictions(samples, names, self.training, self.query)
