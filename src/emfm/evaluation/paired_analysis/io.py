"""Original identities, target axes and calibration-preserving prediction reads."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from .stats import macro_weights, sample_errors, shared_library_clusters


def canonical_folds(directory, index, expected):
    result = {}
    for dataset, count in expected.items():
        items = [r for r in index if r['dataset'] == dataset]
        if len(items) != count or len({r['fold'] for r in items}) != count:
            raise ValueError('Every unique original evaluation fold required')
        fold_groups = []
        for item in items:
            with np.load(Path(directory) / item['directory'] / 'evaluation.npz', allow_pickle=False) as data:
                truth, groups = data['truth'].copy(), data['groups'].astype(str)
            ids = [str(x) for x in item['query_ids'][item['calibration_rows']:]]
            if (len(ids) != len(set(ids)) or truth.shape != (len(ids), len(item['components']))
                    or len(groups) != len(ids) or not len(ids)):
                raise ValueError('Original complete query/composition/component identities required')
            sample_errors(truth, truth)
            if dataset in ('kang', 'baron'):
                donor = item['original_case_audit']['donor']
                units = [str(donor)] * len(ids)
                libraries = [dataset + '|' + sample for sample in ids]
            elif dataset == 'cellbench':
                if '_heldpg_' not in item['fold']:
                    raise ValueError('Original platform and held-amount identity required')
                platform = item['fold'].split('_heldpg_')[0]
                units = [item['fold'] + '|composition=' + g for g in groups]
                libraries = [dataset + '|' + platform + '|' + sample for sample in ids]
            elif dataset == 'gse220605':
                units = ['recipe=' + g for g in groups]
                libraries = [dataset + '|' + sample for sample in ids]
            else:
                raise ValueError('Only original four datasets supported')
            result[dataset, item['fold']] = {
                'item': item, 'ids': ids, 'truth': truth, 'groups': groups,
                'units': units, 'libraries': libraries}
            fold_groups.append(groups)
        weights = macro_weights(fold_groups)
        for item, w in zip(items, weights):
            result[dataset, item['fold']]['weights'] = w
    # These clusters preserve evaluation-library reuse only. Shared fitted
    # references remain fixed, so resulting quantiles are not population CIs.
    for dataset in expected:
        folds = [v for (d, _), v in result.items() if d == dataset]
        units = [u for f in folds for u in f['units']]
        libraries = [u for f in folds for u in f['libraries']]
        clusters = shared_library_clusters(units, libraries)
        offset = 0
        for fold in folds:
            fold['clusters'] = clusters[offset:offset + len(fold['ids'])]
            offset += len(fold['ids'])
        if dataset in ('kang', 'baron') and len(set(clusters)) != {'kang': 8, 'baron': 4}[dataset]:
            raise ValueError('Original independent biological donor identities required')
    return result


def aligned_prediction(record, canonical, *, id_key='sample_ids', truth_key='truth'):
    ids = [str(x) for x in record[id_key]]
    if len(ids) != len(set(ids)) or set(ids) != set(canonical['ids']):
        raise ValueError('No missing, duplicate or substituted evaluation identity allowed')
    order = np.asarray([ids.index(x) for x in canonical['ids']])
    truth = np.asarray(record[truth_key], float)[order]
    if truth.shape != canonical['truth'].shape or not np.allclose(truth, canonical['truth'], atol=1e-12, rtol=0):
        raise ValueError('Identical original target values and component order required')
    if record.get('prediction') is None:
        return None
    value = np.asarray(record['prediction'], float)[order]
    if value.shape != truth.shape:
        raise ValueError('Complete original prediction axes required')
    return value


def original_main(parents, canonical, method='shared_count4'):
    answer = {}
    biology = parents['main-biology']
    cases = {}
    for c in json.loads((biology / 'cases.json').read_text()):
        key = c['dataset'], c['case_id']
        if key in cases:
            raise ValueError('Unique original biological cases required')
        cases[key] = c
    for line in (biology / 'predictions.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r['method'] != method:
            continue
        key = r['dataset'], r['case_id']
        if key not in canonical or key in answer:
            raise ValueError('Unique complete main-method biological folds required')
        c, f = cases[key], canonical[key]
        audit = f['item']['original_case_audit']
        if (r['types'] != f['item']['components'] or c['types'] != r['types']
                or r['donor'] != audit['donor'] or r['condition'] != audit['condition']
                or hashlib.sha256(np.asarray(c['genes'], dtype='<i8').tobytes()).hexdigest()
                != audit['gene_positions_sha256']):
            raise ValueError('Exact original gene, type, donor and condition axes required')
        x = {'sample_ids': [r['case_id']], 'truth': [r['UMI_source_truth']],
             'prediction': [r['prediction']] if r['prediction'] is not None else None}
        answer[key] = {'prediction': aligned_prediction(x, f), 'qualified': bool(r['converged'])}
    for dataset in ('cellbench', 'gse220605'):
        with gzip.open(parents['main-' + dataset] / 'predictions.jsonl.gz', 'rt') as stream:
            for line in stream:
                r = json.loads(line)
                if r['method'] != method:
                    continue
                key = dataset, r['fold']
                if key not in canonical or key in answer or r['target'] != canonical[key]['item']['target']:
                    raise ValueError('Original native folds and target definitions required')
                if canonical[key]['item']['components'] != [str(k) for k in range(canonical[key]['truth'].shape[1])]:
                    raise ValueError('Frozen original native component order required')
                answer[key] = {'prediction': aligned_prediction(r, canonical[key]), 'qualified': bool(r['converged'])}
    if set(answer) != set(canonical):
        raise ValueError('All original main-method folds, including failures, required')
    return answer


def external_predictions(directory, canonical, method):
    answer = {}
    for r in json.loads((directory / 'folds.json').read_text()):
        key = r['dataset'], r['fold']
        if key not in canonical or key in answer or r['method'] != method:
            raise ValueError('Complete unique original comparator folds required')
        item = canonical[key]['item']
        path = directory / (item['directory'] + '-predictions.npz')
        prediction = None
        if path.exists() and r['qualified']:
            with np.load(path, allow_pickle=False) as z:
                if z['prediction'].dtype != object:
                    prediction = aligned_prediction(
                        {'sample_ids': z['ids'], 'truth': z['truth'], 'prediction': z['prediction']}, canonical[key])
        if r['qualified'] and prediction is None:
            raise ValueError('Qualified comparator must retain its complete prediction payload')
        answer[key] = {'prediction': prediction, 'qualified': bool(r['qualified'])}
    if set(answer) != set(canonical):
        raise ValueError('No deletion of failed or missing comparator folds allowed')
    return answer
