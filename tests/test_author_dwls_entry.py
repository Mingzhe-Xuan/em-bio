import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import nnls

from emfm.data.independent_mixture import cell_number_truth, independent_sample_axes
from test_cellbench_task import fixture_data
from test_independent_truth import synthetic_table

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('author_dwls_entry', ROOT / 'scripts/run_author_dwls.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class AuthorDWLSEntryTests(unittest.TestCase):
    @contextlib.contextmanager
    def workspace(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as directory:
            try:
                os.chdir(directory)
                Path('configs').mkdir()
                for name in ('author-dwls-control-v1.json', 'cellbench-counts-pilot-v1.json', 'independent-cellmix-v1.json'):
                    Path('configs', name).write_bytes((ROOT / 'configs' / name).read_bytes())
                yield
            finally:
                os.chdir(previous)

    def invoke(self, dataset, run, loader, additional=()):
        calls = []
        def solver(signature, expression):
            calls.append((signature.copy(), expression.copy()))
            weights = nnls(signature, expression)[0]
            return weights / weights.sum()
        with patch(loader[0], return_value=loader[1]), \
             patch('emfm.models.author_dwls.load_author_dwls', return_value=(solver, {'scope': 'controller-test-only'})), \
             patch.dict(os.environ, SLURM_JOB_ID='synthetic', EMFM_JOB_SOURCE_COMMIT='synthetic'), \
             patch('sys.argv', ['entry', '--dataset', dataset, '--run-id', run, *additional]), \
             contextlib.redirect_stdout(io.StringIO()):
            module.main()
        output = Path('runs/author-dwls') / run
        done = json.loads((output / 'completed.json').read_text())
        for name, record in done['artifacts'].items():
            self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), record['sha256'])
        return output, done, calls

    def test_cellbench_all_eight_folds_preserve_RNA_target_and_training_roles(self):
        records, raw, counts = fixture_data()
        data = {tech: {'records': copy.deepcopy(records), 'fractions': raw.copy(), 'counts': counts.copy(),
                       'gene_ids': np.asarray(['g0', 'g1', 'g2'])} for tech in ('celseq2', 'sortseq')}
        with self.workspace():
            output, done, calls = self.invoke('cellbench', 'tiny',
                ('emfm.data.cellbench_task.load_cellbench_cache', (data, {}, {})))
            self.assertEqual(done['eligible_folds'], 8)
            fits = json.loads((output / 'fit_diagnostics.json').read_text())
            self.assertEqual(sum(r['profile'] == 'pooled-smoothed' for r in fits), 72)
            # Equal normalized references share the mean-CPM signature across
            # held amounts: 8 calibration + 12 query wells per platform.
            self.assertEqual(sum(r['profile'] == 'mean-library-cpm' for r in fits), 40)
            self.assertEqual(len(calls), 112)
            rows = [json.loads(r) for r in (output / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 32)
            self.assertLess(max(r['nominal_fraction_macro_rmse'] for r in rows if r['model'].endswith('_calibrated')), .002)
            self.assertGreater(min(r['nominal_fraction_macro_rmse'] for r in rows if r['model'].endswith('_raw')), .04)
            for folder in output.glob('*_heldpg_*'):
                roles = json.loads((folder / 'split.json').read_text())
                self.assertEqual([len(roles[k]) for k in ('reference', 'calibration', 'evaluation')], [9, 6, 3])
                self.assertFalse(set(roles['evaluation']) & (set(roles['reference']) | set(roles['calibration'])))

    def test_independent_all_six_folds_cache_unlabeled_fits_and_ignore_query_labels(self):
        samples = [c + '_' + str(i) for c in ('Jurkat', 'Thp1', 'BT474', 'MCF7', 'T47D', 'hMSC') for i in (1, 2, 3)]
        samples += ['Mix' + str(m) + '_' + r for m in range(1, 7) for r in 'abc']
        axes = independent_sample_axes(samples, cell_number_truth(synthetic_table()))
        data = {'values': np.rint(axes['labels'] * np.arange(1, 7) * 100000 + 2),
                'labels': axes['labels'].copy(), 'groups': axes['groups'], 'pure_components': axes['pure_components'],
                'gene_ids': np.asarray(['g' + str(i) for i in range(6)]), 'sample_ids': np.asarray(samples)}
        loader = 'emfm.data.independent_task.load_independent_cache'
        first = next(iter(axes['folds']))
        with self.workspace():
            output, done, calls = self.invoke('gse220605', 'tiny', (loader, (data, axes['folds'], {})))
            self.assertEqual(done['eligible_folds'], 6)
            self.assertEqual(len(calls), 36)
            self.assertEqual(done['individual_author_fits'], 36)
            rows = [json.loads(r) for r in (output / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 24)
            self.assertLess(max(r['nominal_fraction_macro_rmse'] for r in rows if r['model'].endswith('_calibrated')), .0001)
            for name in axes['folds']:
                roles = json.loads((output / name / 'split.json').read_text())
                self.assertEqual([len(roles[k]) for k in ('reference', 'calibration', 'evaluation')], [18, 15, 3])
            changed = copy.deepcopy(data)
            changed['labels'][axes['folds'][first]['evaluation']] = 1 / 6
            again, _, after_calls = self.invoke('gse220605', 'query-label-change', (loader, (changed, axes['folds'], {})))
            for before, after in zip(calls, after_calls):
                np.testing.assert_array_equal(before[0], after[0])
                np.testing.assert_array_equal(before[1], after[1])
            with np.load(output / first / 'predictions.npz') as a, np.load(again / first / 'predictions.npz') as b:
                for key in a.files:
                    if key != 'nominal_fractions':
                        np.testing.assert_array_equal(a[key], b[key])
            self.assertEqual((output / first / 'calibration.json').read_bytes(), (again / first / 'calibration.json').read_bytes())
