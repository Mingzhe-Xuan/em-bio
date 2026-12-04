import unittest
import numpy as np
from scipy import sparse
from emfm.data.independent_embedding import align_mixed_native_symbols
from emfm.data.cellbench_embedding import aggregate_visible_counts


class AlignmentTests(unittest.TestCase):
    def test_exact_mixed_axis_aggregation_ambiguity_and_support_replay(self):
        x=sparse.csr_matrix([[3,5,7,11,13,17]])
        genes=np.asarray(['A','ENSG1.3','oldB','ENSG3','unknown','B'])
        mapping={'A':'ENSG1','B':'ENSG2','oldB':'ENSG2','C':'ENSG3','D':'ENSG3'}
        aligned,vocab,coverage=align_mixed_native_symbols(x,genes,mapping,['A','B','C','D'])
        np.testing.assert_array_equal(aligned.toarray(),[[8,24]])
        self.assertEqual(vocab['symbols'].tolist(),['A','B'])
        self.assertEqual(coverage['ambiguous_source_genes'],['ENSG3'])
        self.assertAlmostEqual(coverage['mapped_library_fraction'][0],32/56)
        np.testing.assert_array_equal(aggregate_visible_counts(x,genes,vocab).toarray(),aligned.toarray())
        with self.assertRaises(ValueError):align_mixed_native_symbols(x,['same']*6,mapping,['A'])
