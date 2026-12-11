import unittest
from emfm.evaluation.downstream_applications.design import literal_join, numeric_audit, nested_subject_subsets


class ApplicationDesignTests(unittest.TestCase):
    def test_literal_order_and_no_duplicate_subject(self):
        rows = [{'id':'b','person':'B'},{'id':'a','person':'A'}]
        self.assertEqual([r['person'] for r in literal_join(['a','b'],rows,sample_key='id',subject_key='person')],['A','B'])
        with self.assertRaises(ValueError):
            literal_join(['missing'],rows,sample_key='id',subject_key='person')
        with self.assertRaises(ValueError):
            literal_join(['a','b'],[{'id':'a','person':'A'},{'id':'b','person':'A'}],sample_key='id',subject_key='person')

    def test_missing_phenotype_not_zero_imputed(self):
        a=numeric_audit([{'age':'20'},{'age':'NA'},{'age':'70'},{'age':''}],['age'])['age']
        self.assertEqual(a,{'observed':2,'missing':2,'minimum':20.,'maximum':70.})
        with self.assertRaises(ValueError):numeric_audit([{'age':'inf'}],['age'])

    def test_nested_sizes_outcome_free_and_order_invariant(self):
        subjects=['A','B','C','D','E','F']
        a=nested_subject_subsets(subjects,[2,4,6],seed=41)
        self.assertEqual(a,nested_subject_subsets(subjects[::-1],[2,4,6],seed=41))
        self.assertEqual(a['2'],a['4'][:2]);self.assertEqual(a['4'],a['6'][:4])
        with self.assertRaises(ValueError):nested_subject_subsets(subjects,[7],seed=41)


if __name__=='__main__':unittest.main()
