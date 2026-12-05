import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from emfm.models.lineage_family_likelihood import FamilyModelSettings
from emfm.models.lineage_family_likelihood.negative_binomial import NBSettings,features,objective

ROOT=Path(__file__).resolve().parents[1];DIRECTORY=ROOT/'scripts/lineage_family_study'
spec=importlib.util.spec_from_file_location('family_study_fixture',DIRECTORY/'common.py')
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)


class FamilyStudyTests(unittest.TestCase):
    def test_flexible_NB_analytic_score_matches_finite_difference(self):
        model=FamilyModelSettings(early_capture_by_design=(.4,.8))
        A,B,Y=features([2,2,3,4,3],[0,2,1,0,4],[0,1,0,1,1],model)
        theta=np.array([.2,.1,-.1,.2,-.1,-4.,.1,-.2]);settings=NBSettings()
        value,gradient=objective(theta,A,B,Y,settings);numeric=[]
        for j in range(len(theta)):
            plus,minus=theta.copy(),theta.copy();plus[j]+=1e-6;minus[j]-=1e-6
            numeric.append((objective(plus,A,B,Y,settings)[0]-objective(minus,A,B,Y,settings)[0])/2e-6)
        np.testing.assert_allclose(gradient,numeric,atol=1e-7,rtol=1e-5)

    def test_tiny_destructive_simulator_and_no_generated_count_clipping(self):
        model=FamilyModelSettings(early_capture_by_design=(1.,));law={'counts':[4],'probabilities':[1.]}
        arrays=common.simulate_role(6,[0],law,{'v':0.,'r':.4},model,np.random.default_rng(7),1000)
        np.testing.assert_array_equal(arrays['observed_early'],arrays['removed'])
        np.testing.assert_array_equal(arrays['remaining']+arrays['removed'],arrays['actual_initial'])
        np.testing.assert_array_equal(arrays['observed_late'],0)
        with self.assertRaises(common.SimulationResourceLimit):
            common.simulate_role(6,[0],law,{'v':1.,'r':0.},model,np.random.default_rng(7),0)

    def test_observed_only_early_enrollment_keeps_late_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'tiny.npz'
            np.savez(path,train_observed_early=np.array([1,2,3]),train_observed_late=np.array([9,0,2]),
                train_design=np.zeros(3,int),train_actual_initial=np.array([{'DO_NOT_LOAD':True}],object))
            X,Y,D,info=common.load_enrolled(path,'train',2)
            np.testing.assert_array_equal(X,[2,3]);np.testing.assert_array_equal(Y,[0,2])
            self.assertEqual(info['late_zero_enrolled'],1);self.assertEqual(info['enrolled_clones'],2)

    def test_fixed_count_protocol_and_strict_slurm_guard(self):
        plan=json.loads((ROOT/'configs/lineage-family-study-v1.json').read_text());gen=plan['generation']
        count=len(gen['initial_laws'])*len(gen['offspring_cases'])*len(gen['source_train_clone_counts'])*gen['replicates']
        self.assertEqual(count,24);self.assertEqual(count*len(plan['methods']),96)
        self.assertFalse(set(gen['train_design_ids'])&set(gen['test_design_ids']))
        self.assertEqual(plan['model_settings']['early_capture_by_design'][gen['test_design_ids'][0]],.6)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,str(DIRECTORY/'run_study.py'),'--storage-root','not-read',
            '--run-id','not-created','--expected-source','not-used'],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
