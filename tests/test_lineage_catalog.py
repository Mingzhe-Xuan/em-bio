import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import pandas as pd
from emfm.data.lineage_catalog import audit_catalog

COLUMNS = dict(clone='clone', experiment='exp', condition='media', time='day', state='state')


class CatalogTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({'clone': ['-1_E1', '-1_E1', 'a', 'a', 'b', 'nan', 'c'],
                             'exp': [1, 1, 1, 1, 1, 1, 2], 'media': ['unknown', 'unknown', 'I', 'I', 'I', 'I', 'II'],
                             'day': [3, 7, 3, 7, 3, 3, 4], 'state': ['A'] * 7})

    def test_candidate_sentinel_report_never_filters_or_silently_reassigns(self):
        data = self.fixture()
        result = audit_catalog(data, COLUMNS, ['nan'], ['^-1(?:_|$)'])
        self.assertEqual(result['rows'], 7)
        self.assertEqual(result['author_missing_cells'], 1)
        self.assertEqual(result['candidate_unassigned_patterns'][0]['cells'], 2)
        self.assertEqual(result['assigned_clones'], 4)
        self.assertEqual(result['global_singletons'], 2)
        self.assertFalse(result['filters_applied'])
        self.assertFalse(result['candidate_patterns_are_verified_missing_labels'])
        self.assertEqual(len(data), 7)

    def test_collisions_and_early_only_capacity_are_preserved(self):
        data = self.fixture()
        data.loc[3, ['exp', 'media', 'day']] = [2, 'II', 4]
        result = audit_catalog(data, COLUMNS, ['nan'], [])
        self.assertEqual(result['clone_labels_in_multiple_experiments'], 1)
        self.assertEqual(result['clone_labels_in_multiple_conditions'], 1)
        self.assertEqual(result['multiple_experiment_examples'], ['a'])
        group = next(row for row in result['early_only_capacity'] if row['experiment'] == '2')
        self.assertEqual(group['clones_at_least_two'], 0)
        with self.assertRaises(ValueError):
            audit_catalog(data.drop(columns='state'), COLUMNS, [], [])

    def test_entry_guard_and_source_manifest_pin(self):
        root = Path(__file__).resolve().parents[1]
        plan = json.loads((root / 'configs/lineage-catalog-audit-v1.json').read_text())
        self.assertEqual(len(plan['input_manifest_sha256']), 64)
        env = dict(os.environ)
        env.pop('SLURM_JOB_ID', None)
        env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        result = subprocess.run([sys.executable, str(root / 'scripts/lineage_catalog_audit/run_audit.py'), '--inputs', 'not-read',
                                 '--storage-root', 'not-created', '--run-id', 'unused', '--expected-source', 'unused'],
                                capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn('requires Slurm', result.stderr)


if __name__ == '__main__':
    unittest.main()
