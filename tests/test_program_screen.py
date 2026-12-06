import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from emfm.evaluation.program_screen import run_screen
from emfm.evaluation.program_screen.inputs import validated_input

ROOT = Path(__file__).resolve().parents[1]


class ProgramScreenTests(unittest.TestCase):
    def fixture(self):
        plan = json.loads((ROOT/'configs/deconvolution-program-screen-v1.json').read_text())
        plan.update(expected_donors=3, minimum_source_cells=1, expected_observed_pools=6,
                    expected_fit_calls=60, expected_prediction_rows=72,
                    gene_selection={'identity_genes': 3, 'response_genes': 3, 'minimum_total': 1},
                    reference_pseudocount=.001)
        plan['fit_settings']['max_iterations'] = 200
        rows, meta = [], []
        for donor in ['one', 'two', 'three']:
            for condition, values in [('ctrl', [[40, 2, 5, 3], [2, 40, 5, 3]]), ('stim', [[20, 1, 25, 4], [1, 20, 25, 4]])]:
                for label, value in zip(['A', 'B'], values):
                    rows.append(value);meta.append({'ind': donor, 'stim': condition, 'cell': label})
        return sparse.csr_matrix(rows), pd.DataFrame(meta), plan

    def test_tiny_observed_fixture_preserves_denominators_and_known_condition_control(self):
        matrix, metadata, plan = self.fixture()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            result = run_screen(matrix, metadata, plan, directory)
            self.assertEqual((result['observed_pools'], result['fit_calls'], result['prediction_rows']), (6, 60, 72))
            traces = [json.loads(line) for line in (directory/'fit-traces.jsonl').read_text().splitlines()]
            predictions = [json.loads(line) for line in (directory/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(len(traces), 60)
            self.assertEqual(sum(row['reused_fixed_condition_fit'] for row in predictions), 12)
            for row in predictions:
                if row['method'] == 'known_condition':
                    original = next(v for v in predictions if v['fit_id'] == row['fit_id'] and not v['reused_fixed_condition_fit'])
                    self.assertEqual(row['prediction'], original['prediction'])
                    self.assertLess(row['RMSE'], .001)
            for metric in result['metrics']:
                self.assertEqual(metric['returned_rows'], 6)
                self.assertEqual(metric['feasible_predictions'], 6)
            self.assertFalse(result['physical_bulk_truth'])
            self.assertFalse(result['target_truth_used_for_selection'])

    def test_deliberately_failed_fits_stay_in_traces_rows_and_summary_denominators(self):
        matrix, metadata, plan = self.fixture()
        with tempfile.TemporaryDirectory() as temporary, patch('emfm.evaluation.program_screen.evaluate.fit_program_mixture', side_effect=RuntimeError('deliberate tiny fixture failure')):
            directory = Path(temporary)
            result = run_screen(matrix, metadata, plan, directory)
            self.assertEqual(len((directory/'fit-traces.jsonl').read_text().splitlines()), 60)
            self.assertEqual(len((directory/'predictions.jsonl').read_text().splitlines()), 72)
            for metric in result['metrics']:
                self.assertEqual(metric['returned_rows'], 6)
                self.assertEqual(metric['feasible_predictions'], 0)
                self.assertIsNone(metric['RMSE_all_feasible_predictions'])
                self.assertFalse(metric['all_predictions_and_convergence_gates_passed'])

    def test_screen_CLI_refuses_actual_execution_without_Slurm(self):
        env = dict(os.environ)
        env.pop('SLURM_JOB_ID', None);env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        result = subprocess.run([sys.executable, str(ROOT/'scripts/deconvolution_program_screen/run.py'), '--input', 'absent',
                                 '--input-manifest-sha256', '0'*64, '--input-status', 'absent', '--input-status-sha256', '0'*64,
                                 '--storage-root', 'absent', '--run-id', 'tiny', '--expected-source', '0'*40],
                                capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn('requires Slurm', result.stderr)

    def test_missing_type_default_remains_strict_and_optional_exclusion_is_exact(self):
        matrix, metadata, plan = self.fixture()
        matrix = sparse.vstack([matrix, sparse.csr_matrix([[5, 5, 5, 5]])], format='csr')
        metadata = pd.concat([metadata, pd.DataFrame([{'ind': 'one', 'stim': 'ctrl', 'cell': np.nan}])], ignore_index=True)
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):run_screen(matrix, metadata, plan, Path(temporary))
            optional = copy.deepcopy(plan)
            optional['missing_type_policy'] = {'mode': 'exclude_exact_count', 'expected_excluded_cells': 2}
            with self.assertRaises(ValueError):run_screen(matrix, metadata, optional, Path(temporary))
            optional['missing_type_policy']['expected_excluded_cells'] = 1
            with patch('emfm.evaluation.program_screen.evaluate.fit_program_mixture', side_effect=RuntimeError('deliberate tiny fixture failure')):
                run_screen(matrix, metadata, optional, Path(temporary))
            cohort = json.loads((Path(temporary)/'cohort.json').read_text())
            self.assertEqual((cohort['raw_cells'], cohort['missing_type_cells'], cohort['labeled_view_cells']), (13, 1, 12))
            invalid_metadata = metadata.copy();invalid_metadata.loc[0, 'ind'] = np.nan
            with self.assertRaises(ValueError):run_screen(matrix, invalid_metadata, optional, Path(temporary))

    def test_input_hash_failed_status_cross_job_and_mutation_gates(self):
        def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = ['counts-cells-by-genes.npz', 'metadata.csv.gz', 'genes.csv.gz', 'audit.json', 'r-summary.tsv']
            for name in names:(root/name).write_bytes(b'tiny opaque integrity fixture')
            parent = {'complete': True, 'source_asset': {'sha256': 'a'*64}, 'protocol': {'asset': {'sha256': 'a'*64}},
                      'filters_applied': False, 'job_id': 'tiny1', 'source_commit': 'b'*40,
                      'artifacts': {name: {'size': (root/name).stat().st_size, 'sha256': digest(root/name)} for name in names}}
            status = {'job_id': 'tiny1', 'source_commit': 'b'*40, 'exit_code': 0}
            manifest = root/'completed.json';manifest.write_text(json.dumps(parent))
            status_path = root/'status.json';status_path.write_text(json.dumps(status))
            self.assertEqual(validated_input(root, digest(manifest), status_path, digest(status_path), 'a'*64)['job_id'], 'tiny1')
            for changed in [{**status, 'exit_code': 1}, {**status, 'job_id': 'other'}, {**status, 'source_commit': 'c'*40}]:
                status_path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):validated_input(root, digest(manifest), status_path, digest(status_path), 'a'*64)
            status_path.write_text(json.dumps(status))
            (root/names[0]).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):validated_input(root, digest(manifest), status_path, digest(status_path), 'a'*64)


if __name__ == '__main__':unittest.main()
