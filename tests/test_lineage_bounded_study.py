import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1];directory=ROOT/'scripts/lineage_instruments'
def read_module(name,file):
    spec=importlib.util.spec_from_file_location(name,directory/file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
common=read_module('bounded_study_common','common.py')
with patch.dict(sys.modules,{'common':common}):stress=read_module('bounded_study_stress','stress.py')


class BoundedStudyTests(unittest.TestCase):
    def test_fixed_size_laws_mapping_and_exact_theoretical_mean_match(self):
        class Fixed:
            def pareto(self,shape,size):return np.array([0.,1.,2.7])
            def random(self,size):return np.array([0.,.2,.3])
        heavy={'kind':'pareto_floor','shape':3.}
        bounded={'kind':'one_or_two','probability_two':.2020569031595943}
        np.testing.assert_array_equal(stress.draw_multipliers(3,heavy,Fixed()),[1,2,3])
        np.testing.assert_array_equal(stress.draw_multipliers(3,bounded,Fixed()),[2,2,1])
        self.assertAlmostEqual(stress.expected_multiplier(heavy),stress.expected_multiplier(bounded),places=14)

    def test_tiny_serial_conservation_and_no_resource_clipping(self):
        base={'initial_compositions':[[4,0],[0,4],[2,2]],'initial_probabilities':[.25,.25,.5],
              'intervals':[1.,1.],'harvest':[.5,.3,1.]}
        case={'capture':[[1.,1.]]*3,'rates':{'birth':[0.,0.],'death':[0.,0.],'switch':[0.,0.]}}
        law={'kind':'one_or_two','probability_two':0.}
        limits={'max_cells_per_clone':10000,'max_events_per_clone_interval':10000}
        arrays,diagnostic=stress.simulate_size_stress(5,case,base,law,1,limits)
        np.testing.assert_array_equal(sum(arrays['observed_'+str(i)] for i in range(3)),arrays['actual_0'])
        self.assertEqual(diagnostic['branching_events'],0);self.assertFalse(diagnostic['resource_truncation_applied'])
        with self.assertRaises(stress.SimulationResourceLimit):
            stress.simulate_size_stress(5,case,base,law,1,{**limits,'max_cells_per_clone':2})

    def test_shared_early_gram_and_original_observation_reader_sentinel(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'tiny.npz';X=np.array([[2,0],[0,2],[1,1]])
            np.savez(path,observed_0=X,observed_1=X,observed_2=X,
                     actual_0=np.array([{'DO_NOT_LOAD':True}],dtype=object))
            observed=common.load_observations(path)
            pairs=common.tables(observed,{'id':'bounded-c1','settings':{'offset':1}})
            np.testing.assert_array_equal(pairs[0]['G'],pairs[1]['G'])
            np.testing.assert_array_equal(observed[0],X)

    def test_protocol_denominators_and_slurm_guard(self):
        plan=json.loads((ROOT/'configs/lineage-bounded-study-v1.json').read_text())
        stress_plan=plan['stress'];n=len(stress_plan['source_case_ids'])*len(stress_plan['size_laws'])*len(stress_plan['clone_counts'])*stress_plan['replicates']
        self.assertEqual(n,40)
        self.assertEqual(50*len(plan['variants'])*len(plan['solvers']),400)
        self.assertEqual(n*(1+len(plan['variants']))*len(plan['solvers']),400)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,'scripts/lineage_instruments/run_study.py','--temporal-input','not-read',
            '--raw-input','not-read','--storage-root','not-read','--run-id','not-created','--expected-source','not-used'],
            env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
