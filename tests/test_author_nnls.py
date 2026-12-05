import ast
import copy
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

import test_pseudomixture_task as tasks
from emfm.data.download import sha256_file
from emfm.models.author_nnls import load_author_nnls, author_nnls_fractions

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'configs/deconversation-dwls-source-v1.json'
ARCHIVES = ROOT / 'cache/deconvolution-audit'


class AuthorNNLSTests(unittest.TestCase):
    def test_exact_ast_signed_features_axis_order_and_corruption(self):
        entry, record = load_author_nnls(ARCHIVES, MANIFEST)
        spec = json.loads(MANIFEST.read_text())
        with zipfile.ZipFile(ARCHIVES / spec['archive_filename']) as archive:
            tree = ast.parse(archive.read(spec['member']).decode())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_deconv')
        self.assertEqual(record['entry_ast_sha256'], hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest())
        self.assertEqual(entry.__defaults__, ('nnls', True))
        rng = np.random.default_rng(81)
        signature = rng.normal(size=(17, 3)) + 1.3
        target = np.asarray([[.1, .3, .6], [.7, .1, .2]])
        actual = author_nnls_fractions(entry, signature, target @ signature.T, ['c', 'b', 'a'], ['s2', 's1'])
        np.testing.assert_allclose(actual, target, atol=1e-10)
        bulk = pd.DataFrame((target @ signature.T).T, index=np.arange(17), columns=['s2', 's1'])
        reference = pd.DataFrame(signature, index=np.arange(17), columns=['c', 'b', 'a']).iloc[::-1]
        np.testing.assert_allclose(entry(bulk, reference), target, atol=1e-10)
        np.testing.assert_array_equal(entry(bulk * 0, reference), np.zeros((2, 3)))
        with self.assertRaisesRegex(ValueError, 'all-zero'):
            author_nnls_fractions(entry, signature, np.zeros((2, 17)), ['c', 'b', 'a'], ['s2', 's1'])
        with tempfile.TemporaryDirectory() as directory:
            spec['source_sha256'] = '0' * 64
            bad = Path(directory) / 'bad.json';bad.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):load_author_nnls(ARCHIVES, bad)

    def test_complete8_6_artifacts_replay_and_outer_labels_do_not_fit(self):
        spec = importlib.util.spec_from_file_location('author_nnls_entry', ROOT / 'scripts/run_geneformer_author_nnls.py')
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tasks.original_task_directory():
            plan = json.loads((ROOT / 'configs/geneformer-author-nnls-v1.json').read_text())
            plan['author_source'] = str(MANIFEST)
            Path('protocol.json').write_text(json.dumps(plan))
            Path('phase.json').write_bytes((ROOT / 'configs/durable-output-phase-v1.json').read_bytes())
            Path('assets.json').write_text(json.dumps({'variant': 'Geneformer-V1-10M'}))
            for dataset, n in (('cellbench', 8), ('gse220605', 6)):
                folds, source = tasks.PseudomixtureTaskTests().folds(dataset)
                components = json.loads(Path('configs/cellbench-counts-pilot-v1.json' if dataset == 'cellbench' else 'configs/independent-cellmix-v1.json').read_text())['component_order']
                ids, measured_rows, pools = [], [], {}
                for fold in folds:
                    x = fold['counts'].toarray().astype(float)
                    x /= x.sum(axis=1, keepdims=True)
                    for i, s in enumerate(fold['sample_ids']):
                        if s not in ids:ids.append(s);measured_rows.append(x[i])
                    for k, component in enumerate(components):
                        name = (fold['name'] + ':' if dataset == 'cellbench' else 'pure-pooled:') + component
                        r = fold['final_reference'];r = r[fold['pure_components'][r] == k]
                        pools[name] = x[r].mean(axis=0)
                values = np.asarray(measured_rows + list(pools.values()))
                views = {'mean-last': values, 'mean-penultimate': values * 2}
                axes = {'sample_ids': np.asarray(ids + list(pools)), 'kinds': np.asarray(['measured'] * len(ids) + ['reference-pooled'] * len(pools))}
                encoding = {'dataset': dataset, 'source': source, 'model_version': 'V1',
                            'asset_manifest_sha256': sha256_file('assets.json'), 'input_directory': 'input',
                            'integration_directory': 'gate', 'integration_config_sha256': 'g' * 64}
                for changed in (False, True):
                    current = copy.deepcopy(folds)
                    if changed:
                        for f in current:
                            f['labels'] = f['labels'].copy();f['labels'][f['query']] = 1 / len(components)
                    runid = dataset + ('_changed' if changed else '')
                    argv = ['entry', '--dataset', dataset, '--representation-cache', 'representation', '--asset-manifest', 'assets.json',
                            '--archive-directory', str(ARCHIVES), '--protocol', 'protocol.json', '--durable-budget', 'phase.json', '--run-id', runid]
                    with patch.dict(os.environ, SLURM_JOB_ID='tiny', EMFM_JOB_SOURCE_COMMIT='a' * 40), patch('sys.argv', argv), \
                         patch('emfm.data.pseudomixture_task.load_pseudomixture_task', return_value=(current, source)), \
                         patch('emfm.data.geneformer_embeddings.load_embedding_cache', return_value=(views, axes, encoding, {'config_sha256': 'e' * 64})), \
                         patch('emfm.data.geneformer_inputs.load_native_token_cache', return_value=(None, axes, None, {})), \
                         patch('emfm.data.geneformer_embeddings.verify_native_gate', return_value=({}, {'config_sha256': 'g' * 64})), \
                         patch('shutil.disk_usage', return_value=type('Free', (), {'free': 2**40})()), redirect_stdout(io.StringIO()):
                        module.main()
                    root = Path('runs/native-reference-control') / runid
                    done = json.loads((root / 'completed.json').read_text())
                    self.assertEqual(done['eligible_folds'], n)
                    self.assertTrue(done['all_author_replays_verified'])
                    self.assertEqual(len(json.loads((root / 'metrics.json').read_text())), n * 12)
                    for name, asset in done['artifacts'].items():
                        self.assertEqual((root / name).stat().st_size, asset['size'])
                        self.assertEqual(sha256_file(root / name), asset['sha256'])
                    if changed:
                        for f in folds:
                            original = Path('runs/native-reference-control') / dataset / f['name']
                            for name in ('signatures.npz', 'predictions.npz'):
                                with np.load(original / name, allow_pickle=False) as a, np.load(root / f['name'] / name, allow_pickle=False) as b:
                                    for k in a.files:
                                        if k != 'nominal_fractions':np.testing.assert_array_equal(a[k], b[k])


if __name__ == '__main__':unittest.main()
