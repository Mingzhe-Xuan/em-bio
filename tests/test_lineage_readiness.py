import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('readiness_fixture', ROOT/'scripts/lineage_readiness/audit.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


class ReadinessTests(unittest.TestCase):
    def test_global_singletons_new_late_states_and_shared_partition_columns_retained(self):
        plan = json.loads((ROOT/'configs/lineage-readiness-v1.json').read_text())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = pd.DataFrame({'Library': ['LSK_d2_1']*2+['LSK_d4_1']*2+['LK_d2_1'],
                'Time point': [2, 2, 4, 4, 2], 'Starting population': ['p']*5,
                'Well': [0, 0, 1, 1, 0], 'Cell type annotation': ['early', 'early', 'late', 'late', 'early']})
            frame.to_csv(root/'metadata.txt.gz', sep='\t', index=False)
            matrix = sparse.coo_matrix([[1,0,0], [1,0,0], [1,0,0], [0,1,0], [0,0,1]])
            with gzip.open(root/'clone.mtx.gz', 'wb') as handle:mmwrite(handle, matrix)
            result = module.audit_larry_readiness(root, plan)
            self.assertEqual(result['global_observed_singletons'], 2)
            early = next(g for g in result['groups'] if g['partition']=='LSK-prefix' and g['time']==2)
            self.assertEqual(early['full_author_basis_gram']['rank'], 1)
            self.assertEqual(early['full_author_basis_gram']['dimension'], 2)
            self.assertEqual(result['conditional_pairs'][0]['late_observed_cells_outside_early_state_basis'], 2)
            self.assertTrue(result['no_new_clone_filter_applied'])
            self.assertFalse(result['RNA_matrix_read'])
            # Put the first released barcode in a second prefix; never rename/merge it silently.
            matrix = sparse.coo_matrix([[1,0,0], [1,0,0], [1,0,0], [0,1,0], [1,0,0]])
            with gzip.open(root/'clone.mtx.gz', 'wb') as handle:mmwrite(handle, matrix)
            result = module.audit_larry_readiness(root, plan)
            self.assertEqual(result['partition_overlap'][0]['shared_released_clone_columns'], 1)

    def test_missing_label_blocks_affected_group_but_preserves_inventory(self):
        plan = json.loads((ROOT/'configs/lineage-readiness-v1.json').read_text())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pd.DataFrame({'Library': ['LSK_d2_1', 'LSK_d4_1'], 'Time point': [2,4],
                'Starting population': ['p','p'], 'Well': [0,1], 'Cell type annotation': [None,'late']}).to_csv(root/'metadata.txt.gz',sep='\t',index=False)
            with gzip.open(root/'clone.mtx.gz','wb') as handle:mmwrite(handle,sparse.coo_matrix([[1],[1]]))
            result=module.audit_larry_readiness(root,plan)
            self.assertEqual(result['missing_annotations'],1)
            self.assertEqual(len(result['groups']),2)
            self.assertFalse(result['conditional_pairs'])
            with gzip.open(root/'clone.mtx.gz','wb') as handle:mmwrite(handle,sparse.coo_matrix([[0],[1]]))
            result=module.audit_larry_readiness(root,plan)
            self.assertEqual(result['missing_annotations_on_clone_cells'],0)
            self.assertEqual(result['groups'][0]['state_pair_status'],'conditional_rank_diagnostic_only')

    def test_strict_slurm_guard(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,'scripts/lineage_readiness/run_audit.py','--inputs','not-read',
            '--storage-root','not-read','--run-id','not-created','--expected-source','not-used'],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
