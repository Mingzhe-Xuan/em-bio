"""Original native folds with calibration fits fixed before evaluating truth."""
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from emfm.data.independent_task import generic_reference_profiles, logratio_source_yields
from emfm.models.count_mixture import fit_count_mixture, rna_fractions_from_read_weights
from emfm.models.deconvolution_baselines import source_yield_calibration, fraction_mse
from emfm.models.measurement_order.power import PowerObservation
from emfm.models.measurement_order.query import fit_query
from .study import _dense


def fit_fold(task, dataset, metadata, plan, raw_cache):
    """Evaluation labels are deliberately absent from the fit and prediction."""
    source_rows, cal_rows, query_rows = task['reference'], task['calibration'], task['evaluation']
    if set(source_rows) & (set(cal_rows)|set(query_rows)) or set(cal_rows) & set(query_rows):
        raise ValueError('Exact original disjoint roles required')
    counts = _dense(task['counts'], np.arange(task['counts'].shape[0]))
    base = generic_reference_profiles(counts, source_rows, task['pure'], task['labels'].shape[1], metadata['pseudocount'])
    model = PowerObservation(base); key = hashlib.sha256(base.tobytes()).hexdigest()
    results = {}; raw_rows = np.r_[cal_rows, query_rows]; raw = []
    for row in raw_rows:
        identity = (key, str(task['ids'][row]), hashlib.sha256(counts[row].tobytes()).hexdigest())
        if identity not in raw_cache:
            raw_cache[identity] = fit_count_mixture(counts[row], base, solver='squarem',
                                                    max_iter=metadata['count_settings']['max_iter'],
                                                    tol=metadata['count_settings']['tolerance'])
        raw.append(raw_cache[identity])
    complete = all(r['converged'] for r in raw)
    prediction = None
    if complete:
        q = np.stack([r['weights'] for r in raw]); nc = len(cal_rows)
        if dataset == 'cellbench':
            gain = source_yield_calibration(q[:nc], task['labels'][cal_rows], metadata['floor'])
        else:
            gain = logratio_source_yields(q[:nc], task['labels'][cal_rows], task['groups'][cal_rows], metadata['floor'])
        prediction = rna_fractions_from_read_weights(q[nc:], gain['relative_source_yields'])
    results['original_count_mean_calibration'] = {
        'qualified': complete, 'prediction': prediction.tolist() if prediction is not None else None,
        'calibration': gain if complete else None,
        'seconds': float(sum(r['seconds'] for r in raw)), 'count_calls': len(raw)}
    for nonlinear, name in [(False, 'linear_MLE_calibration'), (True, 'power_MLE_calibration')]:
        calibration = model.fit(counts[cal_rows], task['labels'][cal_rows], nonlinear=nonlinear, **plan['calibration_optimizer'])
        queries = [fit_query(model, counts[row], calibration, **plan['query_optimizer']) for row in query_rows]
        complete = calibration.qualified and all(q['qualified'] for q in queries)
        cal_record = asdict(calibration); cal_record['eta'] = calibration.eta.tolist()
        results[name] = {'qualified': bool(complete), 'prediction': [q['theta'] for q in queries] if complete else None,
                         'calibration': cal_record, 'queries': queries,
                         'seconds': calibration.seconds+sum(q['seconds'] for q in queries)}
    return {'fold': task['fold'], 'source': task['source'], 'methods': results,
            'calibration_ids': task['ids'][cal_rows].tolist(), 'evaluation_ids': task['ids'][query_rows].tolist()}


def run_queries(tasks, dataset, metadata, plan, output):
    start = perf_counter(); expected = plan['datasets'][dataset]['folds']
    if len(tasks) != expected or len({t['fold'] for t in tasks}) != expected:
        raise ValueError('Every original native fold required')
    folds, raw_cache = [], {}
    with gzip.open(output/'query-traces.jsonl.gz', 'xt', encoding='utf-8') as trace:
        for task in tasks:
            result = fit_fold(task, dataset, metadata, plan, raw_cache)
            for name, r in result['methods'].items():
                mse = fraction_mse(np.asarray(r['prediction']), task['labels'][task['evaluation']],
                                   task['groups'][task['evaluation']]) if r['qualified'] else None
                folds.append({'fold': task['fold'], 'method': name, 'qualified': r['qualified'], 'MSE': mse,
                              'query_rows': len(task['evaluation']), 'seconds_including_calibration': r['seconds'],
                              'beta': r['calibration']['beta'] if name != 'original_count_mean_calibration' else 1.})
            trace.write(json.dumps(result, default=lambda a: a.tolist() if isinstance(a,np.ndarray) else a)+'\n');trace.flush()
            (output/'progress.json').write_text(json.dumps({'folds': len(folds)//3, 'dataset': dataset}))
    metrics = []
    for name in sorted({f['method'] for f in folds}):
        selected = [f for f in folds if f['method'] == name]; complete = all(f['qualified'] for f in selected)
        metrics.append({'method': name, 'qualified_folds': sum(f['qualified'] for f in selected), 'folds': expected,
                        'RMSE_all_folds': float(np.sqrt(np.mean([f['MSE'] for f in selected]))) if complete else None,
                        'seconds_including_calibration': sum(f['seconds_including_calibration'] for f in selected)})
    original = next(m for m in metrics if m['method'] == 'original_count_mean_calibration')
    replay = original['RMSE_all_folds'] is not None and abs(original['RMSE_all_folds']-plan['datasets'][dataset]['original_pooled_RMSE']) <= plan['replay_tolerance']
    summary = {'dataset': dataset, 'metrics': metrics, 'fold_metrics': folds, 'unique_original_raw_count_cases': len(raw_cache),
               'original_pooled_replay_passed': replay, 'seconds': perf_counter()-start,
               'working_score_only': dataset == 'gse220605', 'target': metadata['target'],
               'timing_scope': 'Per-method includes calibration and all original queries; old cached count times can repeat across folds; full wall time separately',
               'novel_algorithm_claim': False, 'new_benchmark': False}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    if not replay: raise RuntimeError('Original pooled replay failed; all attempts retained')
    return summary
