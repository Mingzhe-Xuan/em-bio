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
from emfm.data.lineage_human_counts import prepare_tasks

ROOT = Path(__file__).resolve().parents[1]
C = dict(clone='clone_exp_id', experiment='exp_id', condition='condition', time='day', state='state')


class HumanCountTests(unittest.TestCase):
    def fixture(self):
        rows = []
        for label, raw, early, late in [('A_I_1', 'rawA', 2, 2), ('B_I_1', 'rawB', 2, 0), ('C_I_1', 'rawC', 3, 1)]:
            rows += [(label, 1, 'I', 1, 'A', raw, label[:1])] * early
            rows += [(label, 1, 'I', 2, 'B', raw, label[:1])] * late
        rows += [('alias_unknown_1', 1, 'unknown', 1, 'A', 'rawA', None), ('nan_I_1', 1, 'I', 1, 'A', None, None)]
        frame = pd.DataFrame(rows, columns=[C['clone'], C['experiment'], C['condition'], C['time'], C['state'], 'clone_id', 'well_id'])
        plan = json.loads((ROOT / 'configs/lineage-human-count-inputs-v1.json').read_text())
        plan.update(minimum_source_clones=1, state_vocabulary=['A', 'B'])
        return frame, plan

    def test_raw_missing_excluded_unknown_separate_and_aliases_share_folds(self):
        frame, plan = self.fixture()
        tasks, summary, catalog = prepare_tasks(frame, plan, C)
        self.assertEqual(summary['raw_unassigned_cells_excluded'], 1)
        self.assertEqual(summary['raw_assigned_unknown_condition_cells'], 1)
        self.assertEqual(summary['alias_groups_with_multiple_labels'], 1)
        labels = catalog['global_clone_labels']
        array = tasks['exp1--mediaI--d1to2']
        first, alias = labels.index('A_I_1'), labels.index('alias_unknown_1')
        self.assertEqual(array['global_clone_fold'][first], array['global_clone_fold'][alias])
        self.assertEqual(array['global_alias_group'][first], array['global_alias_group'][alias])
        self.assertNotIn('nan_I_1', labels)
        self.assertEqual(array['observed_late'][labels.index('B_I_1')], 0)

    def test_saved_cell_uniforms_reconstruct_exact_nested_masks(self):
        frame, plan = self.fixture()
        tasks, _, catalog = prepare_tasks(frame, plan, C)
        array = next(iter(tasks.values()))
        for r in range(plan['mask_replicates']):
            for j, keep in enumerate(plan['keep_probabilities']):
                selected = array['cell_keep_uniforms'][r] < keep
                expected = np.bincount(array['early_cell_clone_columns'][selected], minlength=len(catalog['global_clone_labels']))
                np.testing.assert_array_equal(array['masked_observed_early'][r, j], expected)
        self.assertTrue(np.all(np.diff(array['masked_observed_early'], axis=1) <= 0))

    def test_late_selector_changes_only_outcomes_not_domain_or_early_inputs(self):
        frame, plan = self.fixture()
        original, _, _ = prepare_tasks(frame, plan, C)
        altered, _, _ = prepare_tasks(frame, {**plan, 'late_state_selector': ['A']}, C)
        self.assertEqual(list(original), list(altered))
        for key in original:
            for name in ('base_observed_early', 'global_clone_fold', 'masked_observed_early', 'cell_keep_uniforms'):
                np.testing.assert_array_equal(original[key][name], altered[key][name])
            self.assertEqual(altered[key]['observed_late'].sum(), 0)

    def test_unchanged_observed_study_loader_accepts_saved_array_contract(self):
        frame, plan = self.fixture()
        tasks, _, _ = prepare_tasks(frame, plan, C)
        spec = importlib.util.spec_from_file_location('human_observed_common', ROOT / 'scripts/lineage_observed_study/common.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tiny.npz'
            np.savez_compressed(path, **next(iter(tasks.values())))
            for role in ('train', 'validation', 'test'):
                actual = module.load_role(path, role, {**plan, 'model_settings': {'minimum_early_count': 2}})
                self.assertEqual(len(actual['groups']), 11)

    def test_strict_missing_policy_and_Slurm_guard(self):
        frame, plan = self.fixture()
        with self.assertRaisesRegex(ValueError, 'unassigned'):
            prepare_tasks(frame, {**plan, 'raw_missing_treatment': 'fail_if_any'}, C)
        env = dict(os.environ)
        env.pop('SLURM_JOB_ID', None)
        env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/lineage_human_counts/run_prepare.py'), '--inputs', 'not-read',
                                 '--storage-root', 'not-created', '--run-id', 'unused', '--expected-source', 'unused'], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('requires Slurm', result.stderr)


if __name__ == '__main__':
    unittest.main()
