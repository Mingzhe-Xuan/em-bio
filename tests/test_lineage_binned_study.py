import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1];DIRECTORY=ROOT/'scripts/lineage_binned_study'
spec=importlib.util.spec_from_file_location('binned_study_fixture',DIRECTORY/'common.py')
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)


class BinnedStudyTests(unittest.TestCase):
    def test_observer_only_pair_and_original_parent_path_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'tiny.npz';X=np.array([[2,0],[0,2]])
            np.savez(path,observed_0=X,observed_1=X,regime=np.array([{'DO_NOT_LOAD':True}],object))
            first,last=common.load_observed_pair(path)
            np.testing.assert_array_equal(first,X);np.testing.assert_array_equal(last,X)
        paths={k:Path(k) for k in ('temporal','bounded','consistency')}
        self.assertEqual(common.parent_observation_path({'family':'temporal','dataset_id':'temporal::opaque'},paths),Path('temporal/opaque.npz'))
        self.assertEqual(common.parent_observation_path({'family':'new-memory','dataset_id':'opaque'},paths),Path('consistency/opaque.npz'))
        with self.assertRaises(ValueError):common.parent_observation_path({'family':'temporal','dataset_id':'unconfirmed'},paths)

    def test_independent_confirmation_scenarios_and_prior_replay_guard(self):
        parent=json.loads((ROOT/'configs/lineage-consistency-study-v1.json').read_text())['new']['design']
        plan=json.loads((ROOT/'configs/lineage-binned-study-v1.json').read_text())
        source=json.dumps(parent,sort_keys=True)
        design=common.confirmation_design(parent,plan['confirmation']['scenarios'][-1],plan['confirmation'])
        self.assertEqual(design['regime_rates'],[plan['confirmation']['common_rates']]*2)
        self.assertEqual(json.dumps(parent,sort_keys=True),source)
        answer={'status':'ok','p_value':.5,'statistic':1,'reject_common_operator_at_alpha':False,'bootstrap_statistics':[1,2]}
        common.assert_original_replay(answer,dict(answer))
        with self.assertRaises(ValueError):common.assert_original_replay({**answer,'p_value':.4},answer)

    def test_fixed330_990_counts_and_slurm_guard(self):
        plan=json.loads((ROOT/'configs/lineage-binned-study-v1.json').read_text());new=plan['confirmation']
        count=sum(s['replicates']*2*len(new['clone_counts']) for s in new['scenarios'])
        self.assertEqual(count,200);self.assertEqual(130+count,plan['planned_datasets'])
        self.assertEqual((130+count)*len(plan['variants']),plan['planned_diagnostic_attempts'])
        self.assertEqual(sum(s['replicates']*4 for s in new['scenarios'] if s['expected_common_operator']),120)
        self.assertEqual(sum(s['replicates']*4 for s in new['scenarios'] if not s['expected_common_operator']),80)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,str(DIRECTORY/'run_study.py'),'--temporal-input','not-read',
            '--bounded-input','not-read','--consistency-input','not-read','--storage-root','not-read',
            '--run-id','not-created','--expected-source','not-used'],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
