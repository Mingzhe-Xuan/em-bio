import os
from pathlib import Path
import subprocess
import sys
import unittest


class CellLoadGuardTests(unittest.TestCase):
    def test_population_batch_refuses_non_slurm_execution(self):
        root=Path(__file__).resolve().parents[1]
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,str(root/'scripts/check_cell_load_hypothesis.py'),
              '--storage-root',str(root),'--run-id','guard-must-not-run','--expected-source','0'*40],
              capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2)
        self.assertIn('require Slurm',result.stderr)
