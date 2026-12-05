import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/'scripts/lineage_predictive_audit'
spec=importlib.util.spec_from_file_location('predictive_audit_fixture',DIRECTORY/'audit.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


class PredictiveAuditTests(unittest.TestCase):
    def test_exact_known_channel_and_source_truncation_cancellation(self):
        joint={(2,0):.2,(2,1):.1,(3,0):.3,(3,2):.4}
        result=audit.finite_joint_thinning_prediction(joint,2,.5)
        np.testing.assert_allclose([result['probabilities'][y] for y in (0,1,2)],
            np.array([.1625,.025,.15])/.3375,atol=1e-14)
        extended={key:.6*value for key,value in joint.items()}
        extended.update({(0,99):.1,(1,99):.3})
        other=audit.finite_joint_thinning_prediction(extended,2,.5)
        self.assertAlmostEqual(other['probabilities'][0],result['probabilities'][0])
        self.assertEqual(other['probabilities'].get(99,0),0)
        self.assertGreater(audit.finite_joint_thinning_prediction(extended,1,.5)['probabilities'][99],0)
        self.assertEqual(audit.finite_joint_thinning_prediction(joint,4,.5)['status'],'unsupported_observation')

    def test_tiny_cell_masks_keep_late_zero_and_global_barcode_folds(self):
        matrix=csr_matrix(([1]*6,([0,1,2,3,4,5],[0,0,1,1,0,0])),shape=(6,3))
        frame=pd.DataFrame({'Library':['LK_d4']*4+['LK_d6']*2,
            'Time point':[4]*4+[6]*2,'Starting population':['LK']*6,'Well':[1]*6})
        plan=json.loads((ROOT/'configs/lineage-predictive-audit-v1.json').read_text())
        plan.update(cohort_rules=[{'id':'LK-prefix','regex':'^LK_'}],well_sets=[1],
            expected_tasks=1,mask_replicates=2,keep_probabilities=[1.,.5])
        task=audit.build_count_tasks(matrix,frame,plan)[0];arrays=task['arrays']
        np.testing.assert_array_equal(arrays['base_observed_early'],[2,2,0])
        np.testing.assert_array_equal(arrays['observed_late'],[2,0,0])
        np.testing.assert_array_equal(arrays['masked_observed_early'][:,0],[[2,2,0]]*2)
        self.assertTrue(np.all(arrays['masked_observed_early'][:,1]<=arrays['masked_observed_early'][:,0]))
        self.assertEqual(task['meta']['base_eligible_late_zero'],1)
        np.testing.assert_array_equal(arrays['global_clone_fold'],audit.global_clone_folds(3,plan['split_seed'],plan['split_fractions']))
        changed=matrix.copy();changed[4,0]=0;changed.eliminate_zeros()
        alternate=audit.build_count_tasks(changed,frame,plan)[0]['arrays']
        np.testing.assert_array_equal(alternate['global_clone_fold'],arrays['global_clone_fold'])
        np.testing.assert_array_equal(alternate['cell_uniform_draws'],arrays['cell_uniform_draws'])
        bad=matrix.copy();bad[0,1]=1
        with self.assertRaises(ValueError):audit.build_count_tasks(bad,frame,plan)
        with self.assertRaises(ValueError):audit.build_count_tasks(matrix,frame.iloc[:-1],plan)
        with self.assertRaises(ValueError):audit.build_count_tasks(matrix,frame,{**plan,'keep_probabilities':[1.,.5,.75]})

    def test_fixed_six_tasks_nested_masks_and_slurm_only_entry(self):
        plan=json.loads((ROOT/'configs/lineage-predictive-audit-v1.json').read_text())
        self.assertEqual(len(plan['cohort_rules'])*len(plan['well_sets']),plan['expected_tasks'])
        self.assertEqual(plan['expected_tasks'],6)
        self.assertEqual(plan['keep_probabilities'],[1.,.75,.5,.25])
        self.assertFalse(plan['RNA_read']);self.assertFalse(plan['fit_attempted'])
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,str(DIRECTORY/'run_audit.py'),'--inputs','not-read',
            '--storage-root','not-read','--run-id','not-created','--expected-source','not-used'],
            env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
