import unittest

import numpy as np
from scipy import sparse

from emfm.adapters import GeneAlignment
from emfm.adapters.genes import resolve_gene_symbols


class SymbolMetadataTests(unittest.TestCase):
    def test_declared_index_or_column_preserves_order(self):
        self.assertEqual(resolve_gene_symbols(["B", "A"], index_name="gene_symbol"), ("B", "A"))
        self.assertEqual(resolve_gene_symbols(["EN2", "EN1"], column=["B", "A"]), ("B", "A"))
        self.assertEqual(resolve_gene_symbols(["B", "A"], index_name="gene_symbol", column=["B", "A"]), ("B", "A"))

    def test_conflicting_or_unidentified_symbols_refused(self):
        with self.assertRaisesRegex(ValueError, "conflict"):
            resolve_gene_symbols(["B", "A"], index_name="gene_symbol", column=["A", "B"])
        with self.assertRaisesRegex(ValueError, "No declared"):
            resolve_gene_symbols(["B", "A"], index_name="ensembl_id")
        with self.assertRaisesRegex(ValueError, "lengths"):
            resolve_gene_symbols(["EN1"], column=["A", "B"])

    def test_missing_duplicate_or_empty_symbols_refused(self):
        for names in [["A", "A"], ["A", ""], ["A", None], []]:
            with self.subTest(names=names):
                with self.assertRaises(ValueError):
                    resolve_gene_symbols(names, index_name="gene_symbol")


class GeneAlignmentTests(unittest.TestCase):
    def test_order_values_and_observed_zero_are_preserved(self):
        source = np.array([[0, 5, 9], [4, 7, 2]], dtype=np.int32)
        alignment = GeneAlignment(["B", "A", "C"], ["C", "B", "A"])
        expected = np.array([[9, 0, 5], [2, 4, 7]], dtype=np.int32)
        np.testing.assert_array_equal(alignment.apply(source), expected)
        np.testing.assert_array_equal(alignment.apply(sparse.csr_matrix(source)).toarray(), expected)
        self.assertTrue(sparse.isspmatrix_csr(alignment.apply(sparse.csc_matrix(source))))
        self.assertEqual(alignment.missing_genes, ())
        self.assertEqual(alignment.apply(source).dtype, source.dtype)

    def test_missing_features_require_explicit_padding(self):
        with self.assertRaisesRegex(ValueError, "allow_missing"):
            GeneAlignment(["A"], ["A", "B"])
        alignment = GeneAlignment(["A"], ["B", "A"], allow_missing=True)
        source = np.array([[3.5], [0.0]])
        expected = np.array([[0.0, 3.5], [0.0, 0.0]])
        np.testing.assert_array_equal(alignment.apply(source), expected)
        np.testing.assert_array_equal(alignment.apply(sparse.csr_matrix(source)).toarray(), expected)
        self.assertEqual(alignment.report()["zero_padded_genes"], ["B"])

    def test_explicit_old_name_mapping_is_reported(self):
        alignment = GeneAlignment(["AARS", "B"], ["B", "AARS1"],
                                  source_for_target={"AARS1": "AARS"})
        np.testing.assert_array_equal(alignment.apply([[2, 7]]), [[7, 2]])
        self.assertEqual(alignment.report()["renamed_genes"],
                         [{"target": "AARS1", "source": "AARS"}])

    def test_ambiguous_and_unknown_mappings_are_rejected(self):
        for source, target, mapping in [
            (["A", "A"], ["A"], {}), (["A"], ["A", "A"], {}),
            (["A"], ["B", "C"], {"B": "A", "C": "A"}),
            (["A"], ["B"], {"B": "absent"}),
            (["A"], ["A"], {"absent": "A"}),
            (["A", "B"], ["A"], {"A": "B"}),
        ]:
            with self.subTest(source=source, target=target, mapping=mapping):
                with self.assertRaises(ValueError):
                    GeneAlignment(source, target, source_for_target=mapping)

    def test_wrong_matrix_width_is_rejected(self):
        alignment = GeneAlignment(["A", "B"], ["B"])
        for matrix in [np.ones((2, 3)), sparse.csr_matrix(np.ones((2, 3))), np.ones(2)]:
            with self.subTest(shape=matrix.shape), self.assertRaises(ValueError):
                alignment.apply(matrix)


if __name__ == "__main__":
    unittest.main()
