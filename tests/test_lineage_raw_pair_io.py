import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('raw_observation_reader',ROOT/'scripts/lineage_raw_pairs/data.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class RawPairIOTests(unittest.TestCase):
    def test_only_observed_arrays_loaded_hidden_object_sentinel_never_unpickled(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'tiny.npz';a=np.array([[1,0],[0,1]])
            np.savez(path,observed_0=a,observed_1=a,observed_2=a,
                     actual_0=np.array([{'MUST_NOT_LOAD':True}],dtype=object))
            snapshots=module.load_observed_snapshots(path)
            self.assertEqual(len(snapshots),3)
            for value in snapshots:np.testing.assert_array_equal(value,a)

    def test_replay_entry_refuses_non_slurm_before_inputs_or_output(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,'scripts/lineage_raw_pairs/run_replay.py','--input-run','not-read',
            '--storage-root','not-read','--run-id','not-created','--expected-source','not-used'],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
