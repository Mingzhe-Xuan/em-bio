"""Absolute type errors with the original fold/composition macro weights."""
import numpy as np


def canonical_sample_ids(ids, original, dataset, fold):
    ids=[str(s) for s in ids]
    if len(ids)!=len(set(ids)) or len(original)!=len(set(original)):
        raise ValueError('Unique original and saved sample IDs required')
    if set(ids)==set(original):return ids
    if dataset=='cellbench':
        prefix=fold.split('_heldpg_')[0]+':'
        if all(s.startswith(prefix) for s in ids):
            plain=[s[len(prefix):] for s in ids]
            if set(plain)==set(original) and len(plain)==len(set(plain)):return plain
    raise ValueError('Saved sample namespace is not the original complete query set')


def absolute_reference_rows(datasets):
    result=[]
    for dataset,block in datasets.items():
        for scopes in block['effects'].values():
            for scope,rows in scopes.items():
                key={'fixed_original_queries':'omitted_reference_donor','whole_cohort_deletion':'omitted'}.get(scope)
                if key is None:continue
                for row in rows:
                    for method,mse in row['method_MSE'].items():
                        if mse is not None and (not np.isfinite(mse) or mse<0):
                            raise ValueError('Finite nonnegative absolute MSE required')
                        result.append({'dataset':dataset,'method':method,'scope':scope,'omitted':row[key],
                                       'RMSE':None if mse is None else float(np.sqrt(mse))})
    return result


def absolute_errors(canonical, predictions, expected_rmse, tolerance=5.1e-7):
    if set(predictions) != set(canonical):
        raise ValueError('All original folds, including failures, are required')
    metrics, types, points = [], [], []
    for dataset in expected_rmse:
        folds = [(k, f) for k, f in canonical.items() if k[0] == dataset]
        failed = [k[1] for k, _ in folds if predictions[k]['prediction'] is None or not predictions[k]['qualified']]
        if failed:
            metrics.append({'dataset': dataset, 'complete': False, 'RMSE': None, 'failed_folds': failed})
            continue
        errors, weights = [], []
        names = folds[0][1]['item']['components']
        for key, f in folds:
            q, truth = np.asarray(predictions[key]['prediction']), f['truth']
            if (q.shape != truth.shape or not np.isfinite(q).all() or np.any(q < -1e-8)
                    or not np.allclose(q.sum(1), 1, atol=1e-6, rtol=0)
                    or f['item']['components'] != names):
                raise ValueError('Complete finite predictions on the original type axis required')
            errors.extend((q-truth)**2); weights.extend(f['weights'])
            for i, sample in enumerate(f['ids']):
                for j, name in enumerate(names):
                    points.append({'dataset': dataset, 'fold': key[1], 'sample_id': sample,
                        'type': name, 'truth': float(truth[i,j]), 'prediction': float(q[i,j]),
                        'original_macro_weight': float(f['weights'][i]), 'unit': f['units'][i]})
        w, e = np.asarray(weights), np.asarray(errors)
        if not np.isclose(w.sum(), 1, atol=1e-12):
            raise ValueError('Original macro weights must sum to one')
        rmse = float(np.sqrt(w @ e.mean(1)))
        if expected_rmse[dataset] is None or abs(rmse-expected_rmse[dataset]) > tolerance:
            raise ValueError('Original absolute RMSE replay failed: '+dataset)
        metrics.append({'dataset': dataset, 'complete': True, 'RMSE': rmse, 'failed_folds': []})
        types.extend({'dataset': dataset, 'type': name, 'RMSE': float(np.sqrt(w @ e[:,j]))}
                     for j, name in enumerate(names))
    return metrics, types, points
