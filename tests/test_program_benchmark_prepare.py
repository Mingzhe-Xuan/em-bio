import unittest
import numpy as np
from scipy import sparse
from emfm.data.program_benchmark import paired_training_counts, choose_genes, normalized_reference, observed_pool


class ProgramPreparationTests(unittest.TestCase):
    def fixture(self):
        matrix = sparse.csr_matrix([[8, 1, 0, 1], [0, 1, 8, 1], [2, 6, 0, 2], [0, 6, 2, 2],
                                   [4, 0, 0, 1], [0, 0, 4, 1], [1, 3, 0, 1], [0, 3, 1, 1]])
        return matrix, np.array(['train']*4+['test']*4), np.array(['ctrl', 'ctrl', 'stim', 'stim']*2), np.array(['A', 'B']*4)

    def test_complete_held_out_donor_cannot_change_genes_or_reference(self):
        matrix, donor, condition, label = self.fixture()
        result, audit = paired_training_counts(matrix, donor, condition, label, held_out='test', condition_order=['ctrl', 'stim'], type_order=['A', 'B'])
        changed = matrix.copy().tolil();changed[4:, :] = 999;changed = changed.tocsr()
        other, _ = paired_training_counts(changed, donor, condition, label, held_out='test', condition_order=['ctrl', 'stim'], type_order=['A', 'B'])
        np.testing.assert_array_equal(result, other)
        genes, record = choose_genes(result, identity_genes=1, response_genes=1, minimum_total=2)
        other_genes, _ = choose_genes(other, identity_genes=1, response_genes=1, minimum_total=2)
        np.testing.assert_array_equal(genes, other_genes)
        for value, alternate in zip(normalized_reference(result, genes, pseudocount=.5), normalized_reference(other, other_genes, pseudocount=.5)):
            np.testing.assert_array_equal(value, alternate)
            np.testing.assert_allclose(value.sum(axis=0), 1)
            self.assertTrue((value > 0).all())
        self.assertEqual(audit['training_donors'], ['train'])

    def test_observed_pool_has_conditional_UMI_truth_distinct_from_cell_counts(self):
        matrix = sparse.csr_matrix([[10, 2, 0], [0, 1, 9], [0, 1, 1]])
        counts, truth = observed_pool(matrix, [[0], [1, 2]], [0, 1])
        np.testing.assert_array_equal(counts, [10, 4])
        np.testing.assert_allclose(truth['UMI_source_proportions'], [12/14, 2/14])
        np.testing.assert_allclose(truth['cell_count_proportions'], [1/3, 2/3])
        self.assertFalse(truth['generated_by_model'])

    def test_reference_weights_donors_equally_after_explicit_smoothing(self):
        value = np.zeros((2, 2, 3, 1))
        value[0, :, :, 0] = [8, 1, 1]
        value[1, :, :, 0] = [10, 80, 10]
        expected = ((np.array([8, 1, 1])+.5)/11.5+(np.array([10, 80, 10])+.5)/101.5)/2
        baseline, stimulated = normalized_reference(value, np.array([0, 1, 2]), pseudocount=.5)
        np.testing.assert_allclose(baseline[:, 0], expected)
        np.testing.assert_array_equal(baseline, stimulated)

    def test_invalid_axis_missing_paired_sources_or_reused_cells_fail(self):
        matrix, donor, condition, label = self.fixture()
        with self.assertRaises(ValueError):
            paired_training_counts(matrix, donor, condition, label, held_out='absent', condition_order=['ctrl', 'stim'], type_order=['A', 'B'])
        with self.assertRaises(ValueError):
            paired_training_counts(matrix[:3], donor[:3], condition[:3], label[:3], held_out='train', condition_order=['ctrl', 'stim'], type_order=['A', 'B'])
        with self.assertRaises(ValueError):observed_pool(matrix, [[0], [0, 1]], [0, 1])
        with self.assertRaises(ValueError):observed_pool(matrix, [[0], [1]], [0, 0])


if __name__ == '__main__':unittest.main()
