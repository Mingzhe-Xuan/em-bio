import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/lineage_inputs'))
from inspect_inputs import audit_larry, audit_chspc


class LineageInputTests(unittest.TestCase):
    def test_tiny_larry_retains_singletons_and_reports_multiple_labels(self):
        plan = json.loads((ROOT/'configs/lineage-inputs-v1.json').read_text())['sources']['larry_invitro']
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root/'output'; output.mkdir()
            metadata = pd.DataFrame({'Starting population': ['LK']*4, 'Time point': [2, 2, 4, 4],
                           'Well': [0, 0, 1, 1], 'Library': ['a', 'a', 'b', 'b'],
                           'Cell type annotation': ['undiff']*4})
            metadata.to_csv(root/'metadata.txt.gz', sep='\t', index=False)
            matrix = sparse.coo_matrix([[1, 0], [0, 1], [1, 0], [0, 0]])
            with gzip.open(root/'clone.mtx.gz', 'wb') as handle: mmwrite(handle, matrix)
            result = audit_larry(root, output, plan)
            self.assertEqual(result['cells_without_clone'], 1)
            self.assertEqual(result['groups'][0]['single_cell_clones'], 2)
            self.assertFalse(result['RNA_matrix_read'])
            self.assertEqual(result['conditional_assumption_checks'][0]['status'], 'unexpected_times')
            matrix = sparse.coo_matrix([[1, 1], [0, 1], [1, 0], [0, 0]])
            with gzip.open(root/'clone.mtx.gz', 'wb') as handle: mmwrite(handle, matrix)
            result = audit_larry(root, output, plan)
            self.assertEqual(result['cells_with_multiple_clone_labels'], 1)
            self.assertFalse(result['conditional_assumption_checks'])

    def test_hdf5_obs_only_categorical_missing_and_singleton_accounting(self):
        plan = json.loads((ROOT/'configs/lineage-inputs-v1.json').read_text())['sources']['chspctrack']
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root/'output'; output.mkdir()
            with h5py.File(root/'cells.h5ad', 'w') as handle:
                obs = handle.create_group('obs')
                clone = obs.create_group('clone_exp_id'); clone.attrs['encoding-type'] = 'categorical'
                clone.create_dataset('categories', data=np.array(['a', 'b'], dtype=h5py.string_dtype()))
                clone.create_dataset('codes', data=[0, 1, 0, -1])
                for name, values in [('exp_id', ['e1']*4), ('condition', ['III']*4), ('cell_type', ['p', 'm', 'm', 'p'])]:
                    obs.create_dataset(name, data=np.array(values, dtype=h5py.string_dtype()))
                obs.create_dataset('sample_day_as_int', data=[3, 3, 7, 7])
                handle['X'] = h5py.ExternalLink('MUST_NOT_OPEN_NONEXISTENT_RNA.h5', '/X')
            result = audit_chspc(root, output, plan)
            self.assertEqual(result['rows'], 4)
            self.assertEqual(result['cells_with_clone'], 3)
            self.assertEqual(result['global_single_cell_clones'], 1)
            self.assertFalse(result['RNA_matrix_read'])
            self.assertFalse(result['dynamic_fit_attempted'])
            self.assertEqual(len(result['groups']), 2)

    def test_real_input_cli_refuses_non_slurm_execution(self):
        env = os.environ.copy(); env.pop('SLURM_JOB_ID', None); env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        result = subprocess.run([sys.executable, str(ROOT/'scripts/lineage_inputs/run_audit.py'),
                      '--source', 'larry_invitro', '--inputs', str(ROOT), '--storage-root', str(ROOT),
                      '--run-id', 'guard-must-not-run', '--expected-source', '0'*40],
                      capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn('requires Slurm', result.stderr)


if __name__ == '__main__':
    unittest.main()
