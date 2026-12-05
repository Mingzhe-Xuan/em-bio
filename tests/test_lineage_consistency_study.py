import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1];DIRECTORY=ROOT/'scripts/lineage_consistency'

def module(name):
    spec=importlib.util.spec_from_file_location('consistency_fixture_'+name,DIRECTORY/(name+'.py'))
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result

memory=module('memory');observations=module('observations')


class ConsistencyStudyTests(unittest.TestCase):
    def test_size_regime_assignment_does_not_change_marginals_by_design(self):
        design=json.loads((ROOT/'configs/lineage-consistency-study-v1.json').read_text())['new']['design']
        class Fixed:
            def __init__(self):self.calls=0
            def random(self,n):
                self.calls+=1
                return np.array([.1,.9,.2,.8] if self.calls==1 else [.9,.2,.1,.8])
            def choice(self,m,size,p):return np.array([0,1,2,0])
        associated,z1,s1=memory.draw_design(4,design,'associated',Fixed())
        independent,z2,s2=memory.draw_design(4,design,'independent',Fixed())
        np.testing.assert_array_equal(z1,[1,0,1,0]);np.testing.assert_array_equal(z2,z1)
        np.testing.assert_array_equal(s1,[4,1,4,1]);np.testing.assert_array_equal(s2,[1,4,4,1])
        np.testing.assert_array_equal(associated.sum(axis=1),4*s1)
        np.testing.assert_array_equal(independent.sum(axis=1),4*s2)
        with self.assertRaises(ValueError):memory.draw_design(4,design,'truth-selected',Fixed())

    def test_no_dynamics_serial_destructive_conservation_and_resource_failure(self):
        plan=json.loads((ROOT/'configs/lineage-consistency-study-v1.json').read_text())['new']
        zero={'birth':[0,0],'death':[0,0],'switch':[0,0]}
        design={**plan['design'],'regime_rates':[zero,zero]}
        arrays,info=memory.simulate_memory(6,design,'associated',[[1,1],[1,1]],11,plan['limits'])
        np.testing.assert_array_equal(arrays['observed_0'],arrays['removed_0'])
        np.testing.assert_array_equal(arrays['observed_1'],arrays['removed_1'])
        np.testing.assert_array_equal(arrays['actual_1'],arrays['actual_0']-arrays['removed_0'])
        self.assertEqual(info['branching_events'],0);self.assertFalse(info['resource_truncation_applied'])
        with self.assertRaises(memory.SimulationResourceLimit):
            memory.simulate_memory(6,design,'associated',[[1,1],[1,1]],11,{**plan['limits'],'max_cells_per_clone':1})

    def test_only_observed_pair_loaded_and_metadata_not_taken_from_dataset_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'tiny.npz';X=np.array([[2,0],[0,2]])
            np.savez(path,observed_0=X,observed_1=X,actual_0=np.array([{'DO_NOT_LOAD':True}],object),
                     regime=np.array([{'DO_NOT_LOAD':True}],object))
            first,last=observations.load_pair(path)
            np.testing.assert_array_equal(first,X);np.testing.assert_array_equal(last,X)
        index=[{'dataset_id':'opaque-id','seed':3,'branching_events':0}]
        rows=[{'dataset_id':'opaque-id','seed':3,'case':'known','clones':8,'replicate':0,'method':'corrected-union','truth_gap':4}]
        result=observations.attach_replay_metadata(index,rows)
        self.assertEqual(result[0]['clones'],8);self.assertNotIn('truth_gap',result[0])
        with self.assertRaises(ValueError):observations.attach_replay_metadata(index,rows+rows)

    def test_preregistered_denominators_and_slurm_guard(self):
        plan=json.loads((ROOT/'configs/lineage-consistency-study-v1.json').read_text());new=plan['new']
        count=len(new['capture_cases'])*len(new['clone_counts'])*new['replicates']
        self.assertEqual(count,20)
        self.assertEqual(90+len(new['association_modes'])*count,plan['planned_datasets'])
        self.assertEqual(plan['planned_diagnostic_attempts'],130)
        self.assertEqual(plan['expected_null_datasets'],110);self.assertEqual(plan['expected_alternative_datasets'],20)
        self.assertEqual(plan['time_pair'],[0,1]);self.assertEqual(plan['diagnostic_settings']['bootstrap_replicates'],199)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,str(DIRECTORY/'run_study.py'),'--temporal-input','not-read',
            '--bounded-input','not-read','--storage-root','not-read','--run-id','not-created','--expected-source','not-used'],
            env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
