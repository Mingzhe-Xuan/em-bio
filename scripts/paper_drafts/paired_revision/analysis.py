"""Align frozen primary predictions and share evaluation-cluster resamples."""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

DATASETS = ('gse220605', 'baron', 'kang')
NAMES = dict(zip(DATASETS, ('Mixtures', 'Pancreas', 'PBMC')))
METHODS = {
    'shared_count4': 'GPGA', 'emixed-rna': 'EMixed-RNA',
    'dwls-author-python': 'DWLS pooled', 'dwls-mean-cpm': 'DWLS mean CPM',
    'rna-sieve': 'RNA-Sieve', 'blend-default-full-rna': 'BLEND default',
    'blend-emmap-full-rna': 'BLEND EM-MAP', 'bayesprism-full-rna': 'BayesPrism',
    'music': 'MuSiC', 'music2-t': 'MuSiC2',
    'state-se600m-frozen': 'State 600M frozen',
    'geneformer-cancer-frozen': 'Geneformer cancer frozen', 'DSSC-paper-pcc': 'DSSC',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tsv(raw):
    return list(csv.DictReader(io.StringIO(raw.decode()), delimiter='\t'))


def encode(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def paired_draws(errors, weights, clusters, *, repeats=2000, seed=20261208):
    """Use one multiplicity matrix for every method, retaining macro weights."""
    e, w, c = np.asarray(errors, float), np.asarray(weights, float), np.asarray(clusters, str)
    if (e.ndim != 2 or not len(e) or e.shape[1] < 2 or w.shape != (len(e),)
            or c.shape != w.shape or any(not x for x in c)
            or not np.isfinite(e).all() or not np.isfinite(w).all()
            or np.any(e < 0) or np.any(w <= 0)
            or not np.isclose(w.sum(), 1, atol=1e-12, rtol=0)
            or type(repeats) is not int or repeats < 1):
        raise ValueError('Complete nonnegative errors and original positive unit-sum weights required')
    units, inverse = np.unique(c, return_inverse=True)
    if len(units) < 2:
        raise ValueError('At least two evaluation clusters required')
    rng = np.random.default_rng(seed)
    multiplicities = np.stack([rng.multinomial(len(units), np.full(len(units), 1 / len(units)))
                               for _ in range(repeats)])
    wb = multiplicities[:, inverse] * w
    wb /= wb.sum(axis=1, keepdims=True)
    draws = np.sqrt(wb @ e)
    point = np.sqrt(w @ e)
    delta = draws[:, :1] - draws[:, 1:]
    return {'RMSE': point.tolist(), 'delta_RMSE': (point[0] - point[1:]).tolist(),
            'delta_RMSE_quantiles': np.quantile(delta, [.025, .975], axis=0).T.tolist(),
            'lower_error_fraction': np.mean(delta < 0, axis=0).tolist(),
            'clusters': units.tolist(), 'multiplicities': multiplicities,
            'draw_sha256': hashlib.sha256(multiplicities.astype('<i8').tobytes()).hexdigest(),
            'seed': seed, 'repeats': repeats}


def load_primary(archive, input_root, dssc_root, repository, source_root):
    """Replace archived DSSC diagnostic init0 with the main-table init1."""
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.paired_analysis.io import canonical_folds
    plan = json.loads((source_root / 'configs/deconvolution-paired-analysis-v1.json').read_text())
    spec = plan['parents']['input-bundle']
    index, _ = validated_bundle(input_root, repository / ('logs/job-' + spec['job_id'] + '-status.json'),
                                spec['source'], spec['manifest_sha256'])
    canonical = canonical_folds(input_root, [r for r in index if r['dataset'] in DATASETS],
                                 {d: plan['expected_folds'][d] for d in DATASETS})
    selection = json.loads(archive.read('main-display-selection.json'))
    assert selection['initialization'] == 1 and selection['selector'] == 'paper-pcc'
    summary = json.loads(archive.read('DSSC-main-summary.json'))
    parents = {r['directory']: r for r in summary['parents']}
    scatter = tsv(archive.read('prediction-scatter.tsv'))
    fields = list(scatter[0])
    rows = [r for r in scatter if r['method'] != 'DSSC-paper-pcc']
    provenance = []
    for key, f in canonical.items():
        folder = dssc_root / f['item']['directory']
        parent = parents[folder.name]
        assert digest(folder / 'completed.json') == parent['manifest_sha256']
        manifest = json.loads((folder / 'completed.json').read_text())
        status_path = repository / ('logs/job-' + parent['job_id'] + '-status.json')
        status = json.loads(status_path.read_text())
        assert manifest['complete'] and manifest['job_id'] == parent['job_id']
        assert status['exit_code'] == 0 and status['source_commit'] == manifest['source_commit']
        for name in ['results.json', 'paper-pcc-init1-predictions.npz']:
            spec = manifest['artifacts'][name]
            assert (folder / name).stat().st_size == spec['size'] and digest(folder / name) == spec['sha256']
        result = json.loads((folder / 'results.json').read_text())
        selector = next(r for r in result['selectors'] if r['selector'] == 'paper-pcc')
        run = next(r for r in selector['runs'] if r['initialization'] == 1)
        assert run['qualified']
        with np.load(folder / 'paper-pcc-init1-predictions.npz', allow_pickle=False) as data:
            assert np.array_equal(data['truth'], f['truth'])
            assert np.array_equal(data['groups'].astype(str), f['groups'])
            prediction = data['calibrated_full-rna'].copy()
        assert prediction.shape == f['truth'].shape and np.isfinite(prediction).all()
        for i, sample in enumerate(f['ids']):
            for j, name in enumerate(f['item']['components']):
                rows.append(dict(zip(fields, ['DSSC-paper-pcc', key[0], key[1], sample, str(name),
                            str(f['truth'][i, j]), str(prediction[i, j]), str(f['weights'][i]), f['units'][i]])))
        provenance.append({'dataset': key[0], 'fold': key[1], 'initialization': 1,
                           'producer_job': parent['job_id'], 'manifest_sha256': parent['manifest_sha256'],
                           'prediction_sha256': manifest['artifacts']['paper-pcc-init1-predictions.npz']['sha256'],
                           'status_sha256': digest(status_path)})
    music = json.loads(archive.read('music-diagnostic-replay.json'))
    assert len(music) == 6 and all(r['seed'] == 20261214 for r in music)
    assert {(r['method'], r['dataset']) for r in music} == {(m, d) for m in ['music', 'music2-t'] for d in DATASETS}
    return rows, canonical, provenance


def evaluate(rows, canonical, expected):
    """Audit axes before computing 36 paired effects and replaying 39 scores."""
    from emfm.evaluation.paired_analysis.stats import sample_errors, pair_summary
    grouped = {}
    for row in rows:
        group = grouped.setdefault((row['dataset'], row['method']), {})
        key = row['fold'], row['sample_id'], row['type']
        if key in group:
            raise ValueError('Duplicate prediction axis')
        group[key] = row
    assert set(grouped) == {(d, m) for d in DATASETS for m in METHODS}
    results, replay, draw_payload = [], [], {}
    for dataset in DATASETS:
        errors, weights, clusters = [], [], []
        folds = [(key, f) for key, f in canonical.items() if key[0] == dataset]
        required = {(key[1], sample, str(t)) for key, f in folds for sample in f['ids'] for t in f['item']['components']}
        for method in METHODS:
            assert set(grouped[dataset, method]) == required
        for key, f in folds:
            values = []
            for method in METHODS:
                prediction = np.empty_like(f['truth'])
                for i, sample in enumerate(f['ids']):
                    for j, name in enumerate(f['item']['components']):
                        r = grouped[dataset, method][key[1], sample, str(name)]
                        if (abs(float(r['truth']) - f['truth'][i, j]) > 1e-12
                                or abs(float(r['original_macro_weight']) - f['weights'][i]) > 1e-12
                                or r['unit'] != f['units'][i]):
                            raise ValueError('Truth, original macro weight or evaluation unit mismatch')
                        prediction[i, j] = float(r['prediction'])
                values.append(sample_errors(prediction, f['truth']))
            errors.extend(np.stack(values, axis=1))
            weights.extend(f['weights']); clusters.extend(f['clusters'])
        errors = np.asarray(errors)
        assert len(set(clusters)) == {'gse220605': 6, 'baron': 4, 'kang': 8}[dataset]
        seed = int.from_bytes(hashlib.sha256(('20261208|' + dataset).encode()).digest()[:4], 'big')
        stats = paired_draws(errors, weights, clusters, seed=seed)
        draw_payload[dataset] = stats.pop('multiplicities')
        for i, (method, label) in enumerate(METHODS.items()):
            target = float(next(r['RMSE'] for r in expected if r['dataset'] == dataset and r['method'] == label))
            observed = stats['RMSE'][i]
            assert abs(observed - target) <= 1e-6, (dataset, method, observed, target)
            assert f'{observed * 100:.2f}' == f'{target * 100:.2f}'
            replay.append({'dataset': dataset, 'method': label, 'RMSE': observed,
                           'main_RMSE': target, 'absolute_difference': abs(observed - target)})
            if not i:
                continue
            old = pair_summary(errors[:, 0], errors[:, i], weights, clusters, seed=seed)
            assert abs(old['delta_RMSE'] - stats['delta_RMSE'][i-1]) < 1e-12
            assert np.allclose(old['sensitivity']['delta_RMSE_quantiles'], stats['delta_RMSE_quantiles'][i-1], atol=1e-12, rtol=0)
            results.append({'dataset': dataset, 'method': label, 'delta_RMSE': stats['delta_RMSE'][i-1],
                            'range_low': stats['delta_RMSE_quantiles'][i-1][0],
                            'range_high': stats['delta_RMSE_quantiles'][i-1][1],
                            'lower_error_fraction': stats['lower_error_fraction'][i-1],
                            'seed': seed, 'repeats': 2000, 'clusters': len(stats['clusters']),
                            'draw_sha256': stats['draw_sha256']})
    assert len(results) == 36 and len(replay) == 39
    return results, replay, draw_payload


def table(results):
    lines = [r'\begin{table}[!htb]\centering\small',
             r'\caption{Paired main-task error sensitivity for all baselines in \tabref{tab:main}. Each cell reports $\Delta$RMSE (GPGA minus comparator, in percentage points), followed by the 2.5--97.5 percentile range from 2,000 shared cluster-weight resamples. Negative differences favor GPGA.}\label{tab:music-paired}',
             r'\begin{tabular}{lrrr}\toprule',
             r'Comparator & Mixtures & Pancreas & PBMC\\\midrule']
    for label in list(METHODS.values())[1:]:
        cells = []
        for dataset in DATASETS:
            r = next(r for r in results if r['dataset'] == dataset and r['method'] == label)
            cells.append(r'\shortstack[r]{' + f"{r['delta_RMSE'] * 100:.3f}" + r'\\{' +
                         f"[{r['range_low'] * 100:.3f}, {r['range_high'] * 100:.3f}]" + '}}')
        lines.append(label + ' & ' + ' & '.join(cells) + r'\\[3pt]')
    lines.append(r'\bottomrule\end{tabular}\end{table}')
    return '\n'.join(lines) + '\n'
