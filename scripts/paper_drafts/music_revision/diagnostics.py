"""Replay saved first-seed predictions with the original macro weights."""
import json
import os
from pathlib import Path
from .data import DATASETS, LABELS, digest, encode_tsv, tsv


def export(exported, collection, repository, input_root):
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('EMFM_JOB_SOURCE_COMMIT')
    import numpy as np
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.music2_baseline.study import validate_parent
    from emfm.evaluation.paired_analysis.io import canonical_folds, aligned_prediction
    plan = json.loads((Path(os.environ['EMFM_SOURCE_DIRECTORY']) / 'configs/deconvolution-paired-analysis-v1.json').read_text())
    spec = plan['parents']['input-bundle']
    index, _ = validated_bundle(input_root, repository / ('logs/job-' + spec['job_id'] + '-status.json'),
                                spec['source'], spec['manifest_sha256'])
    index = [r for r in index if r['dataset'] in DATASETS]
    canonical = canonical_folds(input_root, index, {d: plan['expected_folds'][d] for d in DATASETS})
    types = tsv(exported['per-type-errors.tsv']); scatter = tsv(exported['prediction-scatter.tsv'])
    type_fields = list(types[0]); scatter_fields = list(scatter[0]); audit = []
    for method in LABELS:
        for dataset in DATASETS:
            producer = next(r for r in collection['producer-audit'] if r['kind'] == 'main' and
                            r['dataset'] == dataset and r['method'] == method and r['seed'] == 20261214)
            root = Path(producer['output'])
            validate_parent(root, producer['manifest_sha256'])
            errors = []; weights = []; seen = set()
            for row in json.loads((root / 'folds.json').read_text()):
                assert row['budget_valid'] and row['fold'] not in seen
                seen.add(row['fold']); f = canonical[dataset, row['fold']]
                with np.load(root / (row['case'] + '-predictions.npz'), allow_pickle=False) as z:
                    prediction = aligned_prediction({'sample_ids': z['ids'], 'truth': z['truth'],
                                                     'prediction': z['prediction']}, f)
                assert np.isfinite(prediction).all()
                names = f['item']['components']
                errors.extend((prediction - f['truth']) ** 2); weights.extend(f['weights'])
                for i, sample in enumerate(f['ids']):
                    for j, name in enumerate(names):
                        scatter.append({'method': method, 'dataset': dataset, 'fold': row['fold'],
                                        'sample_id': sample, 'type': str(name), 'truth': f['truth'][i, j],
                                        'prediction': prediction[i, j], 'original_macro_weight': f['weights'][i],
                                        'unit': f['units'][i]})
            assert len(seen) == plan['expected_folds'][dataset]
            w = np.asarray(weights); assert abs(w.sum() - 1) < 1e-12
            type_mse = w @ np.asarray(errors); rmse = float(np.sqrt(type_mse.mean()))
            expected = next(x for x in collection['main-results'] if x['dataset'] == dataset and x['method'] == method)
            first = next(x for x in expected['seeds'] if x['seed'] == 20261214)
            assert abs(rmse - first['budget_RMSE']) < 1e-12, (dataset, method, rmse)
            for name, mse in zip(names, type_mse):
                types.append({'method': method, 'dataset': dataset, 'type': str(name),
                              'RMSE': float(np.sqrt(mse)), 'RMSE_x100': float(np.sqrt(mse) * 100)})
            audit.append({'dataset': dataset, 'method': method, 'seed': 20261214, 'RMSE': rmse,
                          'folds': len(seen), 'producer_job': producer['job_id'],
                          'producer_manifest_sha256': producer['manifest_sha256'], 'predictions_ensembled': False})
    exported['per-type-errors.tsv'] = encode_tsv(types, type_fields)
    exported['prediction-scatter.tsv'] = encode_tsv(scatter, scatter_fields)
    exported['music-diagnostic-replay.json'] = (json.dumps(audit, indent=2) + '\n').encode()
    return audit
