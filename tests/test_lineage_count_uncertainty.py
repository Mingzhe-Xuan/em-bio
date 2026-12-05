import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np
from emfm.evaluation.lineage_count_uncertainty import paired_delta,cluster_counts,ClusterResampler,aggregate,interval

ROOT=Path(__file__).resolve().parents[1]


class CountUncertaintyTests(unittest.TestCase):
    def test_seeded_global_draws_and_cluster_validation(self):
        first=cluster_counts([2,8,11],5,7);second=cluster_counts([2,8,11],5,7)
        np.testing.assert_array_equal(first,second);np.testing.assert_array_equal(first.sum(axis=1),[3]*5)
        ClusterResampler([2,8,11],first)
        with self.assertRaises(ValueError):ClusterResampler([2,2,11],first)
        with self.assertRaises(ValueError):ClusterResampler([2,8,11],first+1)

    def test_manual_weighted_means_with_shared_overlapping_groups(self):
        resampler=ClusterResampler([3,8,12],np.array([[2,1,0],[0,1,2],[1,1,1]]))
        first=resampler.group([3,8],[1.,3.]);second=resampler.group([8,12],[3.,5.])
        np.testing.assert_allclose(first,[5/3,3,2]);np.testing.assert_allclose(second,[3,13/3,4])
        np.testing.assert_allclose(aggregate([first,second]),[7/3,11/3,3])
        with self.assertRaises(ValueError):resampler.group([99],[1.])

    def test_empty_draws_are_not_imputed_or_resampled(self):
        resampler=ClusterResampler([1,2],np.array([[2,0],[0,2],[1,1]]))
        first=resampler.group([2],[-1.]);second=resampler.group([1],[1.])
        self.assertTrue(np.isnan(first[0]));np.testing.assert_array_equal(first[1:],[-1,-1])
        summary=interval(first,-1.)
        self.assertEqual(summary['requested_draws'],3);self.assertEqual(summary['valid_draws'],2)
        self.assertEqual(summary['invalid_empty_group_draws'],1);self.assertEqual(summary['percentile_95_interval'],[-1.,-1.])
        combined=interval(aggregate([first,second]),0.)
        self.assertEqual(combined['valid_draws'],1);self.assertEqual(combined['percentile_95_interval'],[0.,0.])

    def test_paired_NLL_direction_and_exact_ids_and_outcomes(self):
        first={'clone_columns':np.array([2,5]),'late':np.array([0,3]),'log_probability':np.log([.5,.25])}
        second={**first,'log_probability':np.log([.25,.5])}
        ids,delta=paired_delta(first,second)
        np.testing.assert_array_equal(ids,[2,5]);np.testing.assert_allclose(delta,[-np.log(2),np.log(2)])
        with self.assertRaises(ValueError):paired_delta(first,{**second,'clone_columns':np.array([5,2])})
        with self.assertRaises(ValueError):paired_delta(first,{**second,'late':np.array([1,3])})
        with self.assertRaises(ValueError):paired_delta(first,{**second,'log_probability':np.array([.1,0.])})

    def test_fixed_protocol_and_strict_Slurm_source_guards(self):
        plan=json.loads((ROOT/'configs/lineage-count-uncertainty-v1.json').read_text())
        self.assertEqual(plan['replicates'],5000);self.assertEqual(len(plan['comparisons']),7)
        self.assertEqual(len(plan['task_ids'])*len(plan['keep_probabilities']),24)
        args=[sys.executable,str(ROOT/'scripts/lineage_count_uncertainty/run_uncertainty.py'),
            '--inputs','not-read','--storage-root','not-read','--run-id','not-created','--expected-source','not-used']
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run(args,env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)
        env.update(SLURM_JOB_ID='tiny_guard_only',EMFM_JOB_SOURCE_COMMIT='different')
        result=subprocess.run(args,env=env,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn('Exact submitted source required',result.stderr)


if __name__=='__main__':unittest.main()
