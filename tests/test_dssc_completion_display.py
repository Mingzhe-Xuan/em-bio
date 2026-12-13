import unittest
import numpy as np
from emfm.evaluation.dssc_completion.display import absolute_errors,canonical_sample_ids,absolute_reference_rows


class AbsoluteDisplayTests(unittest.TestCase):
    def test_both_saved_reference_design_schemas(self):
        data={'x':{'effects':{'m':{'fixed_original_queries':[{'omitted_reference_donor':'d1','method_MSE':{'m':.04}}],
                                 'whole_cohort_deletion':[{'omitted':'d1','method_MSE':{'m':.09}}]}}}}
        rows=absolute_reference_rows(data)
        self.assertEqual([r['omitted'] for r in rows],['d1','d1'])
        self.assertEqual([r['RMSE'] for r in rows],[.2,.3])

    def test_exact_platform_namespace_preserves_identity_and_order(self):
        self.assertEqual(canonical_sample_ids(['celseq2:K2','celseq2:K1'],['K1','K2'],'cellbench','celseq2_heldpg_15p0'),['K2','K1'])
        self.assertEqual(canonical_sample_ids(['K2','K1'],['K1','K2'],'cellbench','celseq2_heldpg_15p0'),['K2','K1'])

    def test_wrong_platform_or_missing_or_duplicate_id_rejected(self):
        for ids in [['sortseq:K1','sortseq:K2'],['celseq2:K1'],['celseq2:K1','celseq2:K1']]:
            with self.assertRaises(ValueError):canonical_sample_ids(ids,['K1','K2'],'cellbench','celseq2_heldpg_15p0')

    def setUp(self):
        self.c = {('x','a'): {'item': {'components':['A','B']}, 'truth':np.array([[1.,0.],[0.,1.]]),
                   'ids':['q1','q2'], 'units':['d1','d1'], 'weights':np.array([.75,.25])}}
        self.p = {('x','a'): {'prediction':np.array([[.8,.2],[.4,.6]]), 'qualified':True}}

    def test_unequal_weights_and_original_units(self):
        expected=np.sqrt(.75*.04+.25*.16)
        metrics,types,points=absolute_errors(self.c,self.p,{'x':expected},1e-12)
        self.assertAlmostEqual(metrics[0]['RMSE'],expected)
        self.assertTrue(all(abs(r['RMSE']-expected)<1e-12 for r in types))
        self.assertEqual(len(points),4)
        self.assertEqual(points[0]['truth'],1.)
        self.assertEqual(points[0]['original_macro_weight'],.75)

    def test_failed_fold_has_no_successful_subset(self):
        self.p['x','a']['qualified']=False
        m,t,p=absolute_errors(self.c,self.p,{'x':None})
        self.assertIsNone(m[0]['RMSE']);self.assertEqual(t,[]);self.assertEqual(p,[])

    def test_missing_fold_and_bad_metric_rejected(self):
        with self.assertRaises(ValueError):absolute_errors(self.c,{}, {'x':.1})
        with self.assertRaises(ValueError):absolute_errors(self.c,self.p,{'x':.1})


if __name__=='__main__':unittest.main()
