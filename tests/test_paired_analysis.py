from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from emfm.evaluation.paired_analysis.stats import macro_weights, pair_summary, sample_errors, shared_library_clusters
from emfm.evaluation.paired_analysis.io import aligned_prediction, canonical_folds, external_predictions, original_main
from emfm.evaluation.paired_analysis.study import run


def tiny_originals(root):
    bundle = root / 'bundle'; bundle.mkdir()
    biology = root / 'biology'; biology.mkdir()
    native = {name: root / name for name in ('cellbench', 'gse220605')}
    for folder in native.values():folder.mkdir()
    external = root / 'external'; external.mkdir()
    parents = {'main-biology': biology, 'main-cellbench': native['cellbench'],
               'main-gse220605': native['gse220605'], 'fake': external}
    index, cases, bpred, epred = [], [], [], []
    npred = {name: [] for name in native}
    expected = {'kang': 16, 'baron': 4, 'cellbench': 8, 'gse220605': 6}
    positions = hashlib.sha256(np.asarray([0, 1], dtype='<i8').tobytes()).hexdigest()
    for dataset, folds in expected.items():
        for i in range(folds):
            biological = dataset in ('kang', 'baron')
            donor = ('kd' + str(i // 2)) if dataset == 'kang' else 'bd' + str(i)
            condition = ('ctrl' if i % 2 == 0 else 'stim') if dataset == 'kang' else 'none'
            fold = dataset + str(i) if biological else ('platform_heldpg_' + str(i) if dataset == 'cellbench' else 'recipe' + str(i))
            truth = np.asarray([[.3, .7]]) if biological else np.asarray([[.3, .4, .3]] * 3)
            components = ['a', 'b'] if biological else ['0', '1', '2']
            ids = [fold] if biological else [dataset + '_' + str(i) + '_lib' + str(j) for j in range(3)]
            groups = [fold] if biological else (['6', '7', '8'] if dataset == 'cellbench' else ['mix' + str(i)] * 3)
            directory = dataset + '_' + str(i)
            (bundle / directory).mkdir()
            np.savez_compressed(bundle / directory / 'evaluation.npz', truth=truth, groups=groups)
            item = {'dataset': dataset, 'fold': fold, 'directory': directory, 'query_ids': ids,
                    'calibration_rows': 0, 'components': components, 'target': 'original-target'}
            if biological:
                item['original_case_audit'] = {'donor': donor, 'condition': condition,
                                              'gene_positions_sha256': positions}
            index.append(item)
            shift = np.zeros(truth.shape[1]); shift[:2] = [.02, -.02]
            prediction = truth + shift
            shift[:2] = [.1, -.1]
            baseline = truth + shift
            if biological:
                cases.append({'dataset': dataset, 'case_id': fold, 'types': components, 'genes': [0, 1]})
                bpred.append({'dataset': dataset, 'case_id': fold, 'method': 'shared_count4',
                    'donor': donor, 'condition': condition, 'types': components,
                    'prediction': prediction[0].tolist(), 'UMI_source_truth': truth[0].tolist(), 'converged': True})
            else:
                npred[dataset].append({'method': 'shared_count4', 'fold': fold,
                    'prediction': prediction.tolist(), 'truth': truth.tolist(), 'sample_ids': ids,
                    'converged': True, 'target': item['target']})
            # A different producer row order must be paired by identity.
            np.savez_compressed(external / (directory + '-predictions.npz'),
                                prediction=baseline[::-1], truth=truth[::-1], ids=np.asarray(ids[::-1]))
            epred.append({'dataset': dataset, 'fold': fold, 'method': 'fake', 'qualified': True})
    (biology / 'cases.json').write_text(json.dumps(cases))
    (biology / 'predictions.jsonl').write_text('\n'.join(json.dumps(r) for r in bpred))
    for dataset, rows in npred.items():
        with gzip.open(native[dataset] / 'predictions.jsonl.gz', 'wt') as f:
            for row in rows:f.write(json.dumps(row) + '\n')
    (external / 'folds.json').write_text(json.dumps(epred))
    settings = {'expected_folds': expected, 'comparators': ['fake'], 'seed': 123,
                'sensitivity_repeats': 20, 'replay_tolerance': 1e-7, 'replay_RMSE': {
                    method: {d: error if d in ('kang', 'baron') else error * np.sqrt(2 / 3)
                             for d in expected} for method, error in [('shared_count4', .02), ('fake', .1)]}}
    return bundle, index, parents, settings


class PairedStatisticsTests(unittest.TestCase):
    def test_optional_rnasieve_extension_preserves_original_analysis(self):
        original = json.loads(Path('configs/deconvolution-paired-analysis-v1.json').read_text())
        extended = json.loads(Path('configs/deconvolution-paired-analysis-rnasieve-v1.json').read_text())
        self.assertEqual(extended['comparators'], original['comparators'] + ['rna-sieve'])
        # Adding a comparator must not select a different weighting, seed or repeat budget.
        back = deepcopy(extended)
        back['version'] = original['version']
        back['comparators'].remove('rna-sieve')
        del back['parents']['rna-sieve'], back['replay_RMSE']['rna-sieve']
        self.assertEqual(back, original)
        parent = extended['parents']['rna-sieve']
        self.assertEqual(parent['job_id'], '3732')
        self.assertEqual(parent['manifest_sha256'],
                         '840054a5262431138ae47acc9de6f605e8760ee182c55d8d4e60ce335c835fa3')
        self.assertEqual(parent['status_sha256'],
                         '9789c0e8e4b253d80fb554b28cc6a8f0d5639286b79a41ff0f1b56ba6f7c7fb9')
        self.assertEqual(parent['protocol_sha256'], original['parents']['emixed-rna']['protocol_sha256'])
        self.assertNotEqual(parent['protocol_sha256'], original['parents']['input-bundle']['protocol_sha256'])
        self.assertEqual(set(extended['replay_RMSE']['rna-sieve']), set(original['expected_folds']))

    def test_macro_rmse_is_root_of_weighted_mse_not_mean_of_roots(self):
        result = pair_summary([0., .04], [.01, .01], [.75, .25], ['a', 'b'], repeats=50, seed=7)
        self.assertAlmostEqual(result['RMSE_a'], .1)
        self.assertAlmostEqual(result['RMSE_b'], .1)
        self.assertAlmostEqual(result['delta_RMSE'], 0.)
        self.assertAlmostEqual(result['delta_MSE'], 0.)
        self.assertFalse(result['sensitivity']['nominal_confidence_interval'])
        self.assertFalse(result['delete_unit_analysis_refitted'])
        self.assertAlmostEqual(result['units'][0]['delete_unit_fixed_predictions']['RMSE_a'], .2)
        again = pair_summary([0., .04], [.01, .01], [.75, .25], ['a', 'b'], repeats=50, seed=7)
        self.assertEqual(result, again)

    def test_original_equal_fold_equal_composition_weights(self):
        weights = macro_weights([['x', 'x', 'y'], ['a']])
        np.testing.assert_allclose(weights[0], [.125, .125, .25])
        np.testing.assert_allclose(weights[1], [.5])
        self.assertAlmostEqual(sum(w.sum() for w in weights), 1.)
        with self.assertRaises(ValueError):macro_weights([])
        with self.assertRaises(ValueError):macro_weights([[]])

    def test_library_reuse_joins_units_and_one_cluster_has_no_interval(self):
        clusters = shared_library_clusters(['A', 'B', 'C', 'C'], ['lib1', 'lib1', 'lib2', 'lib3'])
        self.assertEqual(clusters, ['A', 'A', 'C', 'C'])
        result = pair_summary([.1, .2], [.2, .1], [.5, .5], ['donor', 'donor'], repeats=20)
        self.assertEqual(result['sensitivity']['resampling_clusters'], 1)
        self.assertIsNone(result['sensitivity']['delta_RMSE_quantiles'])
        self.assertIsNone(result['units'][0]['delete_unit_fixed_predictions'])

    def test_invalid_scores_weights_and_non_simplex_rows_rejected(self):
        for weights in ([1., 1.], [0., 1.], [-1., 2.], [float('nan'), .5]):
            with self.assertRaises(ValueError):pair_summary([.1, .2], [.2, .1], weights, ['a', 'b'])
        with self.assertRaises(ValueError):pair_summary([-.1], [.2], [1.], ['a'])
        with self.assertRaises(ValueError):pair_summary([.1], [.2], [1.], ['a'], repeats=True)
        with self.assertRaises(ValueError):sample_errors([[.4, .4]], [[.3, .7]])
        with self.assertRaises(ValueError):sample_errors([[.4, .6]], [[.3, .7, 0.]])

    def test_sample_identity_reordering_and_truth_component_checks(self):
        canonical = {'ids': ['a', 'b'], 'truth': np.asarray([[.2, .8], [.4, .6]])}
        r = {'sample_ids': ['b', 'a'], 'truth': [[.4, .6], [.2, .8]],
             'prediction': [[.3, .7], [.1, .9]]}
        np.testing.assert_array_equal(aligned_prediction(r, canonical), [[.1, .9], [.3, .7]])
        for broken in (dict(r, sample_ids=['a', 'a']), dict(r, sample_ids=['b', 'c']),
                       dict(r, truth=[[.6, .4], [.8, .2]])):
            with self.assertRaises(ValueError):aligned_prediction(broken, canonical)

    def test_original_four_dataset_integration_units_and_replays(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle, index, parents, settings = tiny_originals(root)
            canonical = canonical_folds(bundle, index, settings['expected_folds'])
            self.assertEqual(len(canonical), 34)
            for dataset, n in [('kang', 8), ('baron', 4), ('cellbench', 24), ('gse220605', 6)]:
                clusters = {c for (d, _), f in canonical.items() if d == dataset for c in f['clusters']}
                self.assertEqual(len(clusters), n)
            output = root / 'out'; output.mkdir()
            result = run(bundle, index, parents, settings, output)
            self.assertEqual(result['complete_comparisons'], 4)
            self.assertFalse(result['full_procedure_CI_completed'])
            effects = json.loads((output / 'paired_effects.json').read_text())
            self.assertTrue(all(r['delta_MSE'] < 0 for r in effects))
            self.assertTrue(all(not r['sensitivity']['nominal_confidence_interval'] for r in effects))

    def test_failed_comparator_keeps_full_denominator_and_no_partial_effect(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle, index, parents, settings = tiny_originals(root)
            path = parents['fake'] / 'folds.json'
            rows = json.loads(path.read_text()); rows[0]['qualified'] = False
            path.write_text(json.dumps(rows))
            output = root / 'out'; output.mkdir()
            result = run(bundle, index, parents, settings, output)
            self.assertEqual(result['comparisons'], 4)
            self.assertEqual(result['complete_comparisons'], 3)
            failure = json.loads((output / 'failure_summary.json').read_text())[0]
            self.assertEqual(failure['expected_folds'], 16)
            self.assertEqual(len(failure['failed_folds']), 1)
            self.assertIsNone(failure['delta_MSE'])
            self.assertFalse(failure['successful_only_summary_produced'])

    def test_gene_axis_tampering_or_missing_fold_fails_before_pairing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle, index, parents, settings = tiny_originals(root)
            canonical = canonical_folds(bundle, index, settings['expected_folds'])
            cases = json.loads((parents['main-biology'] / 'cases.json').read_text())
            cases[0]['genes'] = [1, 0]
            (parents['main-biology'] / 'cases.json').write_text(json.dumps(cases))
            with self.assertRaises(ValueError):original_main(parents, canonical)
            with self.assertRaises(ValueError):canonical_folds(bundle, index[1:], settings['expected_folds'])
            path = parents['fake'] / 'folds.json'
            rows = json.loads(path.read_text());path.write_text(json.dumps(rows[:-1]))
            with self.assertRaises(ValueError):external_predictions(parents['fake'], canonical, 'fake')

    def test_slurm_guard_precedes_nonexistent_layout_or_plan_reads(self):
        env = dict(os.environ)
        env.pop('SLURM_JOB_ID', None);env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        p = subprocess.run([sys.executable, 'scripts/paired_analysis/run.py',
            '--layout', 'missing', '--layout-sha256', 'missing', '--storage-root', 'missing',
            '--run-id', 'missing', '--expected-source', 'missing'], env=env, capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('Slurm', p.stderr)
        self.assertNotIn('FileNotFoundError', p.stderr)


if __name__ == '__main__':
    unittest.main()
