import unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse
from emfm.evaluation.music_major.contracts import reference_view,probe_weights,case_probe_count,extend_arrays,complete_summary,native_R_seed
from emfm.evaluation.music_major.analysis import paired_seed_losses,reference_effects,common_warm_boundary


class MusicMajorContracts(unittest.TestCase):
    def test_native_seed_mapping_precedes_R_integer_conversion(self):
        for seed in [0,20261214,20261215,20261216,2**31-1,2**31,2**32-1]:
            self.assertEqual(native_R_seed(seed),seed%2147483647)
        self.assertEqual(native_R_seed(20261214+2147483647),20261214)
        for seed in [True,-1,2**32,20261214.,'20261214']:
            with self.assertRaises(ValueError):native_R_seed(seed)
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
    def test_reference_ranges_require_all_contexts_and_keep_query_set_fixed(self):
        donors=['a','b'];anchors=[{'donor':d,'condition':'ctrl','case_id':d,'truth':'fixed','method':'shared_count4',
            'qualified':True,'MSE':.01} for d in donors]
        deleted=[{**row,'omitted':next(d for d in donors if d!=row['donor'])} for row in anchors]
        seed=[{'fold':r['case_id'],'omitted':r.get('omitted'),'budget_valid':True,'MSE':.04} for r in anchors+deleted]
        result=reference_effects(anchors,deleted,[seed],donors,'music')
        np.testing.assert_allclose(result['fixed_query_delta_RMSE_range'],[-.1,-.1])
        seed[-1]['budget_valid']=False
        self.assertIsNone(reference_effects(anchors,deleted,[seed],donors,'music')['fixed_query_delta_RMSE_range'])
        with self.assertRaises(ValueError):reference_effects(anchors,deleted,[seed[:-1]],donors,'music')
    def test_efficiency_uses_original_configured_seed_for_exact_prediction_replay(self):
        from emfm.evaluation.music_major.provider import Provider
        q=np.asarray([[.2,.8]])
        with patch('emfm.evaluation.music_major.provider.infer',return_value=(q,np.ones(1,bool),np.ones(1,bool),{})) as native:
            p=Provider('music2-t',author='author',rscript='R',r_library='lib',output='scratch',seed=20261214)
            p.infer([[1,2]],None,sparse.eye(2),[0,1],88,{'dataset':'kang','source_groups':['d1','d2'],
                'query_ids':['q'],'components':['a','b'],'original_case_audit':{'donor':'q'}})
            self.assertEqual(native.call_args.kwargs['seed'],20261214)
    def test_query_timing_boundary_is_invariant_to_extra_calibration_stages(self):
        summary=[{'dataset':'kang','method':'music','cold_mean_seconds':99.}]
        stages=[{'stage':'warm_query_'+str(i),'wall_seconds':float(i),'complete':True} for i in range(1,6)]
        stages+=[{'stage':'warm_query_'+str(i)+'_calibration','wall_seconds':100.,'complete':True} for i in range(1,6)]
        workers=[{'dataset':'kang','method':'music','mode':'warm','complete':True,'detail':{'stages':stages}}]
        answer=common_warm_boundary(summary,workers)[0]
        self.assertEqual(answer['warm_mean_seconds'],3.);self.assertEqual(answer['cold_mean_seconds'],99.)
        stages.pop(0)
        self.assertIsNone(common_warm_boundary(summary,workers)[0]['warm_mean_seconds'])


if __name__=='__main__':unittest.main()
