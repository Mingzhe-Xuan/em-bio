import unittest

import numpy as np

from emfm.evaluation.prediction import replicate_distribution_scores, selection_score


class ReplicateEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.samples = np.zeros((3, 8, 1))
        self.evaluation = dict(pca_targets=np.array([[0.]]*99+[[10.]]),
            replicate_ids=np.array(['large']*99+['small']))

    def test_equal_replicate_weights_ignore_cell_count_imbalance(self):
        scores = replicate_distribution_scores(self.samples, self.evaluation)
        self.assertAlmostEqual(scores['projected_sw1_replicate_macro_mean'], 5)
        self.assertAlmostEqual(scores['centered_projected_sw1_replicate_macro_mean'], 0)
        self.assertEqual([r['observed_cells'] for r in scores['replicate_point_scores']], [99, 1])
        self.assertAlmostEqual(selection_score(scores, 'replicate-macro'), 5)
        self.assertAlmostEqual(selection_score(dict(projected_sw1_mean=.1), 'pooled'), .1)

    def test_duplicating_one_replicate_cells_does_not_change_macro(self):
        base=replicate_distribution_scores(self.samples, self.evaluation)
        other=dict(pca_targets=np.array([[0.],[10.]]), replicate_ids=np.array(['large','small']))
        result=replicate_distribution_scores(self.samples, other)
        self.assertEqual(base['projected_sw1_replicate_macro_mean'],result['projected_sw1_replicate_macro_mean'])

    def test_legacy_no_labels_is_unchanged_and_cannot_request_macro(self):
        self.assertEqual(replicate_distribution_scores(self.samples, {'pca_targets':np.zeros((2,1))}), {})
        with self.assertRaisesRegex(ValueError,'replicate labels'):
            selection_score(dict(projected_sw1_mean=.1), 'replicate-macro')

    def test_missing_misaligned_or_invalid_label_refused(self):
        for labels in [np.array(['a']), np.array(['']*100), np.array([None]*100), np.array(['NA']*100)]:
            with self.subTest(labels=labels[:1]), self.assertRaises(ValueError):
                replicate_distribution_scores(self.samples, {**self.evaluation,'replicate_ids':labels})
        with self.assertRaises(ValueError):
            replicate_distribution_scores(self.samples[:2],self.evaluation)
