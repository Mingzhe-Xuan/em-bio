import unittest
import numpy as np
from scipy import sparse
from emfm.evaluation.music_major.contracts import reference_view,probe_weights,case_probe_count,extend_arrays,complete_summary
from emfm.evaluation.music_major.analysis import paired_seed_losses


class MusicMajorContracts(unittest.TestCase):
    def test_RNA_units_are_depth_invariant_without_mutating_measurements(self):
        x=sparse.csr_matrix([[1,2],[3,1],[4,2],[2,5]],dtype=float);old=x.toarray().copy()
        args=([0,0,1,1],['a','b','a','b'],2,'RNA-library')
        a,_,g,meta=reference_view(x,*args)
        b,_,_,_=reference_view(x.multiply(np.asarray([4,7,2,3])[:,None]),*args)
        np.testing.assert_allclose(a.toarray(),b.toarray(),rtol=1e-14)
        np.testing.assert_array_equal(x.toarray(),old)
        self.assertEqual(len(set(g)),4);self.assertFalse(meta['biological_donors_claimed'])
    def test_biological_counts_and_whole_donor_exclusion(self):
        x=sparse.csr_matrix([[1,2],[3,1],[4,2],[2,5]])
        y,_,g,meta=reference_view(x,[0,0,1,1],['a','b','a','b'],2,'single-cell','q')
        np.testing.assert_array_equal(x.toarray(),y.toarray());self.assertEqual(len(set(g)),2)
        self.assertTrue(meta['biological_donors_claimed'])
        with self.assertRaises(ValueError):reference_view(x,[0,0,1,1],['a','q','a','q'],2,'single-cell','q')
    def test_no_fabricated_source_replication(self):
        with self.assertRaises(ValueError):reference_view(sparse.csr_matrix([[1,2],[3,1]]),[0,1],['a','b'],2,'RNA-library')
    def test_source_probes_have_separate_fixed_randomness(self):
        a,b=probe_weights(6,32,55);c,d=probe_weights(6,32,55)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
        np.testing.assert_allclose(a.sum(1),1);self.assertFalse(np.array_equal(a,b))
        with self.assertRaises(ValueError):probe_weights(14,8,55)
    def test_structural_case_support_never_counts_as_real_subjects(self):
        self.assertEqual(case_probe_count(1,6,'structural',32),32)
        self.assertEqual(case_probe_count(89,6,'structural',32),0)
        self.assertEqual(case_probe_count(25,14,'structural',32),32)
        self.assertEqual(case_probe_count(89,6,'always',32),32)
        self.assertEqual(case_probe_count(1,6,'none',32),0)
    def test_original_predictions_are_never_overwritten(self):
        original={'sample_ids':np.asarray(['a','b']),'type_names':np.asarray(['x','y']),
                  'GPGA':np.asarray([[.2,.8],[.4,.6]]),'GPGA__qualified':np.ones(2,bool)}
        out=extend_arrays(original,{'MuSiC':(original['GPGA'],[True,True])})
        for key in original:np.testing.assert_array_equal(original[key],out[key])
        with self.assertRaises(ValueError):extend_arrays(original,{'GPGA':(original['GPGA'],[True,True])})
    def test_incomplete_folds_or_stops_cannot_form_a_success_subset_score(self):
        rows=[{'fold':str(i),'budget_valid':True,'author_stopped':i!=1,'MSE':.01} for i in range(3)]
        s=complete_summary(rows,3);self.assertAlmostEqual(s['budget_RMSE'],.1);self.assertIsNone(s['strict_RMSE'])
        rows[1]['budget_valid']=False;self.assertIsNone(complete_summary(rows,3)['budget_RMSE'])
        with self.assertRaises(ValueError):complete_summary(rows[:2],3)
    def test_seed_losses_are_not_an_optimistic_prediction_ensemble(self):
        truth=np.eye(2);keys=[(d,'fold') for d in ['kang','baron','cellbench','gse220605']]
        canonical={key:{'truth':truth,'weights':[.5,.5],'clusters':['a','b']} for key in keys}
        primary={key:{'prediction':truth,'qualified':True} for key in keys}
        first={key:truth for key in keys};second={key:truth[::-1] for key in keys}
        result=paired_seed_losses(canonical,primary,[first,second],repeats=0)
        for row in result:self.assertAlmostEqual(row['MSE_b'],.5)
    def test_missing_seed_fold_blocks_the_complete_analysis(self):
        with self.assertRaises(ValueError):paired_seed_losses({('kang','a'):{}},{},[{}])


if __name__=='__main__':unittest.main()
