import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1];DIRECTORY=ROOT/'scripts/lineage_observed_study'
spec=importlib.util.spec_from_file_location('observed_study_fixture',DIRECTORY/'common.py')
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)


class ObservedStudyTests(unittest.TestCase):
    def plan(self):
        plan=json.loads((ROOT/'configs/lineage-observed-study-v1.json').read_text())
        plan.update(keep_probabilities=[1.,.5],mask_replicates=2)
        return plan

    def fixture(self,path,test_late=99):
        X=np.array([2,3,4,2,1]);Y=np.array([0,2,0,test_late,5]);fold=np.array([0,0,1,2,0])
        masked=np.array([[X,[2,2,3,2,0]],[X,[2,3,2,1,1]]])
        np.savez(path,base_observed_early=X,observed_late=Y,global_clone_fold=fold,masked_observed_early=masked,
            early_cell_rows=np.array([{'forbidden_unused_array':True}],object))

    def test_observed_reader_roles_early_filter_late_zero_and_unused_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'tiny.npz';self.fixture(path)
            train=common.load_role(path,'train',self.plan())
            np.testing.assert_array_equal(train['source_early'],[2,3]);np.testing.assert_array_equal(train['source_late'],[0,2])
            self.assertEqual(len(train['groups']),3)
            self.assertTrue(all(np.any(row['late']==0) for row in train['groups']))
            self.fixture(path,test_late=12345);other=common.load_role(path,'train',self.plan())
            np.testing.assert_array_equal(train['source_late'],other['source_late'])
            np.testing.assert_array_equal(common.load_role(path,'test',self.plan())['source_clone_columns'],[3])
            with self.assertRaises(ValueError):common.load_role(path,'all',self.plan())

    def test_equal_level_mask_clone_weights_and_exact_pattern_compression(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'tiny.npz';self.fixture(path);plan=self.plan()
            training=common.load_role(path,'train',plan)
            collapsed,info=common.augmentation(training,plan)
            raw,raw_info=common.augmentation(training,{**plan,'collapse_regression_patterns':False})
            self.assertEqual(info['retention_weight_totals'],{'1.0':.5,'0.5':.5})
            self.assertLess(len(collapsed[0]),len(raw[0]));self.assertEqual(info['original_augmented_rows'],6)
            # An independent nonlinear criterion is unchanged by compression.
            criterion=lambda arrays:float(arrays[3]@(arrays[0]**2+arrays[1]*arrays[2]**2))
            self.assertAlmostEqual(criterion(collapsed),criterion(raw),places=14)
            self.assertFalse(info['biological_replicates_from_masks'])
            with self.assertRaises(ValueError):common.augmentation({**training,'role':'test'},plan)

    def test_validation_only_selection_and_prediction_failure_denominators(self):
        plan=self.plan();rows=[]
        for s in [1.,.5]:
            for rep in range(1 if s==1 else 2):
                rows.append({'role':'validation','keep_probability':s,'replicate':rep,'fit_valid':True,'status':'ok_prediction','nll':1. if s==1 else 3.})
        self.assertEqual(common.macro_validation(rows,plan),2.)
        with self.assertRaises(ValueError):common.macro_validation([{**r,'role':'test'} for r in rows],plan)
        self.assertIsNone(common.macro_validation([{**r,'fit_valid':False} for r in rows],plan))
        candidates=[{'components':1,'fit_valid':True,'validation_macro_nll':2.},
            {'components':2,'fit_valid':True,'validation_macro_nll':2.},
            {'components':4,'fit_valid':False,'validation_macro_nll':1.}]
        self.assertEqual(common.select_components(candidates),1)
        prediction={'log_probability':np.log([.5,.25]),'late_zero_probability':np.array([.5,.2]),'mean':np.array([1.,2.])}
        metrics=common.predictive_metrics(prediction,[0,3]);self.assertEqual(metrics['late_zero'],1)
        self.assertAlmostEqual(metrics['nll'],-np.log(.125)/2)
        self.assertEqual(common.predictive_metrics({**prediction,'mean':np.array([np.inf,2.])},[0,3])['status'],'invalid_predictive_distribution')

    def test_fixed_real_protocol_denominators_and_strict_Slurm_entry(self):
        plan=json.loads((ROOT/'configs/lineage-observed-study-v1.json').read_text())
        n=len(plan['task_ids']);k=len(plan['components']);o=len(plan['optimizers']);b=len(plan['regression_kinds']);m=len(plan['prediction_modes'])
        self.assertEqual(n*(k*o+b),plan['planned_fit_calls'])
        self.assertEqual(n*(k*o*len(plan['fit_settings']['start_seeds'])+b*2),plan['planned_start_attempts'])
        groups=1+(len(plan['keep_probabilities'])-1)*plan['mask_replicates']
        self.assertEqual(n*2*(k*o*m+b)*groups,plan['planned_prediction_group_rows'])
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        args=[sys.executable,str(DIRECTORY/'run_study.py'),'--inputs','not-read','--storage-root','not-read','--run-id','not-created','--expected-source','not-used']
        result=subprocess.run(args,env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)
        env.update(SLURM_JOB_ID='tiny_guard_only',EMFM_JOB_SOURCE_COMMIT='different')
        result=subprocess.run(args,env=env,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn('Exact submitted source required',result.stderr)


if __name__=='__main__':unittest.main()
