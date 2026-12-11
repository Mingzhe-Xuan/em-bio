import unittest
from emfm.evaluation.downstream_applications.design import literal_join, numeric_audit, nested_subject_subsets
import numpy as np
from pathlib import Path
import os
import subprocess
import sys
from emfm.evaluation.downstream_applications.fitting import source_pools, reference_panel, fit_query
from unittest.mock import patch
from emfm.evaluation.downstream_applications.statistics import correlation, partial_correlation, oof_flow, paired_error, bh_adjust
from emfm.evaluation.downstream_applications.refit_uncertainty import weighted_oof_flow, paired_spearman_difference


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

    def test_reference_pool_counts_and_identity(self):
        x=np.arange(1,49).reshape(8,6)
        ids=np.asarray(['s'+str(i) for i in range(8)])
        labels=np.asarray(['B']*4+['A']*4)
        blocks,names,audit=source_pools(x,ids,labels,pools=3)
        self.assertEqual(names,['A','B'])
        np.testing.assert_array_equal(blocks[0].sum(axis=1),x[4:].sum(axis=0))
        np.testing.assert_array_equal(blocks[1].sum(axis=1),x[:4].sum(axis=0))
        reordered=source_pools(x[::-1],ids[::-1],labels[::-1],pools=3)
        for a,b in zip(blocks,reordered[0]):np.testing.assert_array_equal(a,b)
        self.assertEqual(audit,reordered[2])

    def test_reference_panel_only_and_gene_alignment(self):
        blocks=[np.asarray([[100,120],[5,4],[2,2],[2,1],[1,2]],float),
                np.asarray([[2,1],[5,4],[100,120],[2,1],[1,2]],float)]
        genes=np.asarray(['A','B','C','D','E'])
        ix,_=reference_panel(blocks,genes,4)
        self.assertEqual(set(ix[:2]),{0,2})
        rev,_=reference_panel([x[::-1] for x in blocks],genes[::-1],4)
        self.assertEqual(genes[ix].tolist(),genes[::-1][rev].tolist())
        with self.assertRaises(ValueError):reference_panel(blocks,genes,6)

    def test_flow_calibration_never_sees_query_targets(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(30,3));y=rng.uniform(size=(30,2));folds=np.arange(30)%3
        before,_=oof_flow(x,y,folds)
        changed=y.copy();changed[folds==0]=.99
        after,_=oof_flow(x,changed,folds)
        np.testing.assert_array_equal(before[folds==0],after[folds==0])

    def test_partial_df_and_paired_error_sign(self):
        rng=np.random.default_rng(6);x=rng.normal(size=40);c=rng.normal(size=(40,2));y=x+2*c[:,0]+rng.normal(size=40)*.2
        a=partial_correlation(x,y,c)
        self.assertEqual(a['df'],36);self.assertGreater(a['r'],.9)
        truth=np.zeros((20,2));better=truth+.1;worse=truth+.5
        d=paired_error(better,worse,truth,resamples=40)
        self.assertLess(d['interval'][1],0)
        np.testing.assert_allclose(bh_adjust([.04,.001,.2]),[.06,.003,.2])

    def test_rank_correlation_bootstrap_and_constant_status(self):
        x=np.arange(1.,16.)
        a=correlation(x,-x*x,rank=True,resamples=40)
        self.assertAlmostEqual(a['r'],-1.)
        np.testing.assert_allclose(a['interval'],[-1.,-1.])
        self.assertEqual(correlation(x,np.ones(15),resamples=40)['status'],'constant_variable')

    def test_actual_statistics_cli_rejects_local_execution_before_reading_data(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        script=Path(__file__).resolve().parents[1]/'scripts/downstream_applications/analyze.py'
        r=subprocess.run([sys.executable,str(script),'--fit-directory','missing-input',
            '--storage-root','missing-root','--run-id','test'],capture_output=True,text=True,env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('statistics require Slurm',r.stderr)
        self.assertNotIn('FileNotFoundError',r.stderr)

    def test_query_failure_preserves_diagnostic_and_other_methods(self):
        reference=np.asarray([[4.,3.,1.,2.],[1.,2.,4.,3.],[2.,1.,1.,2.],[1.,2.,2.,1.]])
        reference/=reference.sum(axis=0)
        reference=reference.reshape(4,2,2);pooled=reference.mean(axis=2)
        with patch('emfm.evaluation.downstream_applications.fitting.fit_case',side_effect=ValueError('Feasible component simplex required')):
            fits=fit_query(np.asarray([40.,30.,20.,10.]),reference,pooled,{}, {})
        self.assertFalse(fits['GPGA']['converged'])
        self.assertIn('simplex',fits['GPGA']['error'])
        for name in ['count-multi','count-pooled','NNLS-multi']:
            self.assertTrue(np.isfinite(fits[name]['weights']).all())
            self.assertAlmostEqual(fits[name]['weights'].sum(),1.)

    def test_weighted_readout_matches_replicated_subjects_and_fixed_roles(self):
        rng=np.random.default_rng(83);x=rng.normal(size=(15,3));y=rng.uniform(size=(15,2));folds=np.arange(15)%3
        ordinary,baseline=oof_flow(x,y,folds)
        weighted,mean=weighted_oof_flow(x,y,folds,np.ones(15))
        np.testing.assert_allclose(weighted,ordinary,atol=1e-13);np.testing.assert_allclose(mean,baseline,atol=1e-13)
        w=np.asarray([0,1,2,1,3]*3)
        weighted,_=weighted_oof_flow(x,y,folds,w)
        duplicated,_=oof_flow(np.repeat(x,w,axis=0),np.repeat(y,w,axis=0),np.repeat(folds,w))
        np.testing.assert_allclose(np.repeat(weighted,w,axis=0),duplicated,atol=1e-12)

    def test_same_correlations_have_zero_paired_uncertainty(self):
        x=np.arange(20.,dtype=float);a=paired_spearman_difference(x,x,x[::-1],resamples=40)
        self.assertEqual(a['rho_difference_GPGA_minus_control'],0.)
        np.testing.assert_array_equal(a['interval'],[0.,0.])


if __name__=='__main__':unittest.main()
