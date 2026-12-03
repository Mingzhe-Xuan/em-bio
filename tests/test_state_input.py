import unittest

import numpy as np
from scipy import sparse

from emfm.data.state_input import prepare_native_state_counts


class StateInputTests(unittest.TestCase):
    def test_low_integer_counts_are_ambiguous_raw_but_explicit_log_round_trips(self):
        source = sparse.csr_matrix([[1, 2, 3], [36, 1, 0]], dtype=np.int32)
        log_counts, diagnostics = prepare_native_state_counts(source)
        self.assertEqual(diagnostics['raw_heuristic_ambiguous_cells'], 1)
        self.assertTrue(diagnostics['native_log_branch_supported'])
        np.testing.assert_allclose(np.expm1(log_counts.toarray()), source.toarray(), rtol=1e-6)
        np.testing.assert_array_equal(source.toarray(), [[1, 2, 3], [36, 1, 0]])
        self.assertFalse(diagnostics['library_normalization_applied'])

    def test_large_exponentiated_count_already_triggers_native_raw_branch(self):
        _, diagnostics = prepare_native_state_counts(sparse.csr_matrix([[16, 1]]), 'raw')
        self.assertEqual(diagnostics['raw_heuristic_ambiguous_cells'], 0)
        self.assertEqual(diagnostics['representation'], 'raw')

    def test_already_normalized_negative_nonfinite_or_empty_libraries_rejected(self):
        for value in [[[.5, 1]], [[-1, 1]], [[np.nan, 1]], [[0, 0], [1, 2]]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                prepare_native_state_counts(sparse.csr_matrix(value))
