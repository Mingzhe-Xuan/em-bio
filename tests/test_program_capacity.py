import contextlib
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from emfm.evaluation.program_capacity import capacity_plan, validate_metrics
from emfm.evaluation.count_supported_programs.fitting import prepare_count_programs, fit_case
from emfm.evaluation.count_supported_programs.native import run_native_count_programs
from emfm.evaluation.count_supported_programs.study import run_count_program_study
from test_affine_cone_studies import native_tiny
from test_count_program_studies import tiny_case


def plans(m):
    base = json.loads(Path('configs/deconvolution-count-supported-programs-v1.json').read_text())
    settings = json.loads(Path('configs/deconvolution-program-capacity-v1.json').read_text())
    return base, settings, capacity_plan(base, settings, m)


class CapacityPlanTests(unittest.TestCase):
    def test_fixed_grid_is_optional_and_does_not_change_defaults(self):
        for m in (1, 2, 4, 8, 16):
            base, _, plan = plans(m)
            original = deepcopy(base)
            self.assertEqual(plan['program_groups'], m)
            self.assertEqual(plan['primary_method'], f'shared_count_M{m}')
            self.assertEqual(plan['program_method_partitions'][f'shared_count_random_M{m}'], 'count_random')
            self.assertEqual(plan['methods'][:-2], base['controls'])
            for key in ('seed', 'parents', 'raw_input', 'fit_settings', 'count_program_fit',
                        'count_program_prior', 'biological_reference_pseudocount',
                        'native_datasets', 'program_controls', 'profile_controls'):
                self.assertEqual(plan[key], original[key])
            plan['count_program_prior']['profile_prior'] = 99
            self.assertEqual(base, original)
            self.assertEqual(base['primary_method'], 'shared_count4')

    def test_modified_base_and_unplanned_capacities_rejected(self):
        base, settings, _ = plans(4)
        for m in (True, 0, 3, 32, 4.0, None):
            with self.assertRaises(ValueError):
                capacity_plan(base, settings, m)
        base['seed'] += 1
        with self.assertRaises(ValueError):
            capacity_plan(base, settings, 4)

    def test_complete_m4_metrics_must_replay_existing_results(self):
        _, settings, _ = plans(4)
        metrics = [{'dataset': name, 'method': 'shared_count_M4', 'cases': count,
                    'certified_cases': count, 'RMSE_all_cases': settings['primary_M4_RMSE'][name]}
                   for name, count in [('kang', 16), ('baron', 4)]]
        result = validate_metrics({'metrics': metrics}, 'kang-baron', 4, settings)
        self.assertTrue(all(r['M4_replay_passed'] for r in result))
        metrics[0]['RMSE_all_cases'] += 1e-5
        with self.assertRaises(ValueError):
            validate_metrics({'metrics': metrics}, 'kang-baron', 4, settings)

    def test_missing_duplicate_and_failed_denominators_not_hidden(self):
        _, settings, _ = plans(8)
        good = {'method': 'shared_count_M8', 'folds': 8, 'certified_folds': 7, 'RMSE_all_folds': None}
        result = validate_metrics({'metrics': [good]}, 'cellbench', 8, settings)
        self.assertEqual(result[0]['qualified_units'], 7)
        self.assertIsNone(result[0]['RMSE'])
        for metrics in ([], [good, good], [dict(good, folds=7)],
                        [dict(good, RMSE_all_folds=.1)],
                        [dict(good, certified_folds=8)],
                        [dict(good, certified_folds=8, RMSE_all_folds=float('nan'))]):
            with self.assertRaises(ValueError):
                validate_metrics({'metrics': metrics}, 'cellbench', 8, settings)
        _, settings, _ = plans(4)
        with self.assertRaises(ValueError):
            validate_metrics({'metrics': [dict(good, method='shared_count_M4')]}, 'cellbench', 4, settings)

    def test_explicit_alias_preserves_legacy_mathematical_path(self):
        base, _, plan = plans(1)
        base['program_groups'] = 1
        case, raw = tiny_case()
        counts = [case['training_counts'][:, :, k].T for k in range(2)]
        parts, _, learned = prepare_count_programs(case['reference'], counts, plan, 'tiny|case')
        self.assertTrue(learned['converged'])
        old = fit_case(case['observed'], case['reference'], 'shared_count4', parts, base, raw_joint=raw['joint_weights'])
        new = fit_case(case['observed'], case['reference'], 'shared_count_M1', parts, plan, raw_joint=raw['joint_weights'])
        self.assertEqual(old['converged'], new['converged'])
        np.testing.assert_array_equal(old['weights'], new['weights'])
        np.testing.assert_array_equal(old['group_amplitudes'], new['group_amplitudes'])
        self.assertEqual(new['program_count'], 1)
        for aliases in ({'shared_count4': 'count'}, {'new': 'invented'}):
            bad = dict(plan, program_method_partitions=aliases)
            with self.assertRaises(ValueError):
                fit_case(case['observed'], case['reference'], 'shared_count_M1', parts, bad, raw_joint=raw['joint_weights'])

    def test_native_roles_and_failures_retained_with_new_method_labels(self):
        task, groups, _, metadata = native_tiny()
        _, _, plan = plans(1)
        plan['native_datasets']['cellbench'] = {'folds': 1, 'original_pooled_RMSE': 0.}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            result = run_native_count_programs([task], 'cellbench', metadata, plan, directory,
                                               reference_groups={'tiny': groups})
            self.assertEqual(len(result['metrics']), 4)
            learned = next(r for r in result['metrics'] if r['method'] == 'shared_count_M1')
            self.assertEqual(learned['certified_folds'], 1)
            calibrations = json.loads((Path(directory) / 'calibrations.json').read_text())
            self.assertTrue(all(r['calibration_ids'] == ['c0', 'c1'] for r in calibrations))
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), patch(
                'emfm.evaluation.count_supported_programs.native.fit_program_case',
                return_value={'converged': False, 'status': 'injected-empty-or-rank-failure'}):
            result = run_native_count_programs([task], 'cellbench', metadata, plan, directory,
                                               reference_groups={'tiny': groups})
            row = next(r for r in result['metrics'] if r['method'] == 'shared_count_M1')
            self.assertEqual(row['folds'], 1)
            self.assertEqual(row['certified_folds'], 0)
            self.assertIsNone(row['RMSE_all_folds'])

    def test_biological_truth_does_not_select_programs_or_predictions(self):
        _, _, plan = plans(1)
        case, raw = tiny_case()
        plan.update(expected_pools=1, datasets={'tiny': {'expected_pools': 1, 'expected_donors': 1}})
        plan['biological_reference_pseudocount']['tiny'] = .5
        parents = [{('tiny', 'case', m): {'fit': raw, 'attempt_wall_seconds': 1.}
                    for m in plan[key]} for key in ('profile_controls', 'coherent_controls', 'program_controls')]
        answers = []
        for truth in (np.array([.5, .5]), np.array([.95, .05])):
            with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                result = run_count_program_study(
                    [dict(case, truth=truth)], plan, directory, parent_profile_fits=parents[0],
                    parent_coherent_fits=parents[1], parent_program_fits=parents[2])
                self.assertTrue(result['all_original_references_and_controls_replayed'])
                rows = [json.loads(line) for line in (Path(directory) / 'predictions.jsonl').read_text().splitlines()]
                answers.append(next(r['prediction'] for r in rows if r['method'] == 'shared_count_M1'))
        np.testing.assert_array_equal(*answers)

    def test_actual_cli_rejects_without_slurm_before_reading_real_files(self):
        env = dict(os.environ)
        env.pop('SLURM_JOB_ID', None)
        env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        result = subprocess.run([sys.executable, 'scripts/program_capacity/run.py',
            '--dataset', 'cellbench', '--program-count', '4', '--storage-root', 'missing',
            '--run-id', 'missing', '--expected-source', 'missing'], env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Slurm', result.stderr)
        self.assertNotIn('FileNotFoundError', result.stderr)


if __name__ == '__main__':
    unittest.main()
