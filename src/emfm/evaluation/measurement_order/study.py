"""Original CellBench split: fit mixture 1, score mixture 2; no query fitting."""
from dataclasses import asdict
import json
import time

import numpy as np

from emfm.models.measurement_order.power import PowerObservation, PowerFit


def _dense(matrix, rows):
    selected = matrix[np.asarray(rows)]
    return selected.toarray().astype(float) if hasattr(selected, 'toarray') else np.asarray(selected, float)


def fold_diagnostic(task, records, pseudocount, settings):
    """Only original reference and mixture 1/2 training counts enter statistics."""
    ref_rows = np.asarray(task['reference'])
    cal_rows = np.asarray(task['calibration'])
    mixes = np.asarray([str(r['source_metadata']['mix']) for r in records])
    inner = cal_rows[mixes[cal_rows] == '1']
    valid = cal_rows[mixes[cal_rows] == '2']
    if len(inner) == 0 or len(valid) == 0 or set(ref_rows) & set(cal_rows):
        raise ValueError('Exact original pure source and disjoint balanced anchor roles required')
    if set(ref_rows) & set(task['evaluation']) or set(cal_rows) & set(task['evaluation']):
        raise ValueError('Evaluation rows must not enter any source or calibration fit')
    train_labels, validation_labels = task['labels'][inner], task['labels'][valid]
    if not np.allclose(train_labels, 1/3, rtol=0, atol=1e-12) or not np.allclose(validation_labels, 1/3, rtol=0, atol=1e-12):
        raise ValueError('Only originally declared balanced anchors, no skewed composition labels')
    source = _dense(task['counts'], ref_rows)
    pure = np.asarray(task['pure'])[ref_rows]
    columns = []
    for k in range(3):
        if not np.any(pure == k):
            raise ValueError('Actual pure reference for every original type required')
        values = source[pure == k].sum(axis=0) + pseudocount
        columns.append(values / values.sum())
    reference = np.column_stack(columns)
    model = PowerObservation(reference)
    train, validation = _dense(task['counts'], inner), _dense(task['counts'], valid)
    result = {'fold': task['fold'], 'source': task['source'], 'genes': len(reference),
              'reference_wells': len(ref_rows), 'inner_calibration_wells': len(inner),
              'independent_validation_wells': len(valid), 'new_query_fits': 0,
              'reference_ids': task['ids'][ref_rows].tolist(), 'inner_ids': task['ids'][inner].tolist(),
              'validation_ids': task['ids'][valid].tolist(), 'methods': {}}
    raw = PowerFit(np.zeros(3), 1., True, [], 0.)
    fits = {'linear_no_calibration': raw}
    fits['linear_MLE_calibration'] = model.fit(train, train_labels, nonlinear=False, **settings)
    fits['power_MLE_calibration'] = model.fit(train, train_labels, nonlinear=True, **settings)
    for name, fit in fits.items():
        fit_record = asdict(fit)
        fit_record['eta'] = fit.eta.tolist()
        result['methods'][name] = {'fit': fit_record, 'validation': model.predict(fit, validation, validation_labels),
                                   'information': model.information(np.ones(3)/3, fit.eta, fit.beta)
                                   if fit.qualified else None}
    # A generic gene-bias control with the same labels and original .5 prior.
    # Here both anchor roles have the same composition. This control cannot
    # establish a mixing law or recover a new composition from this score.
    empirical = train.sum(axis=0) + pseudocount
    empirical /= empirical.sum()
    per_well = -(validation @ np.log(empirical)) / validation.sum(axis=1)
    result['methods']['balanced_gene_bias_control'] = {
        'validation': {'qualified': True, 'equal_well_NLL': float(np.mean(per_well)),
                       'RNA_weighted_NLL': float(np.average(per_well, weights=validation.sum(axis=1))),
                       'wells': len(valid)},
        'scope': 'Saturated balanced-anchor prediction, not a tested composition estimator'}
    return result


def summarize(records):
    methods = sorted(records[0]['methods'])
    summary = {'folds': len(records), 'new_query_fits': 0, 'methods': [],
               'scope': 'Known balanced-anchor prediction only; no query accuracy or biological replication'}
    summary['power_parameters'] = [
        {'fold': r.get('fold'), 'source': r.get('source'),
         'beta': r['methods']['power_MLE_calibration'].get('fit', {}).get('beta'),
         'fit_qualified': r['methods']['power_MLE_calibration']['validation']['qualified'],
         'information': r['methods']['power_MLE_calibration'].get('information')}
        for r in records]
    for name in methods:
        qualified = [r['methods'][name]['validation'] for r in records
                     if r['methods'][name]['validation']['qualified']]
        summary['methods'].append({'method': name, 'folds': len(records), 'qualified_folds': len(qualified),
                                   'mean_equal_well_NLL': float(np.mean([r['equal_well_NLL'] for r in qualified]))
                                   if len(qualified) == len(records) else None})
    pairs = []
    for r in records:
        a = r['methods']['power_MLE_calibration']['validation']
        b = r['methods']['linear_MLE_calibration']['validation']
        if a['qualified'] and b['qualified']:
            pairs.append(a['equal_well_NLL'] - b['equal_well_NLL'])
    summary['power_vs_linear'] = {'qualified_pairs': len(pairs), 'folds': len(records),
                                  'power_wins': sum(v < 0 for v in pairs),
                                  'mean_difference_qualified_only_diagnostic': float(np.mean(pairs)) if pairs else None,
                                  'complete_comparison': len(pairs) == len(records)}
    return summary


def run(tasks, records_by_platform, pseudocount, settings, output):
    start, records = time.perf_counter(), []
    if len(tasks) != 8 or len({t['fold'] for t in tasks}) != 8:
        raise ValueError('All eight original CellBench folds required')
    with (output/'folds.jsonl').open('w') as stream:
        for task in tasks:
            record = fold_diagnostic(task, records_by_platform[task['source']], pseudocount, settings)
            stream.write(json.dumps(record) + '\n'); stream.flush()
            records.append(record)
            (output/'progress.json').write_text(json.dumps({'folds': len(records), 'new_query_fits': 0}))
    summary = summarize(records)
    summary['seconds'] = time.perf_counter() - start
    (output/'summary.json').write_text(json.dumps(summary, indent=2))
    return summary
