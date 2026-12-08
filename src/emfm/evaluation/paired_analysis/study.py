"""Fixed-prediction analyses only; full-procedure bootstrap remains separate."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .io import canonical_folds, external_predictions, original_main
from .stats import pair_summary, sample_errors


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False))


def write_rows(path, rows):
    if not rows:
        Path(path).write_text('')
        return
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def run(input_directory, index, parents, settings, output):
    output = Path(output)
    canonical = canonical_folds(input_directory, index, settings['expected_folds'])
    main = original_main(parents, canonical)
    effects, samples, units, failures, audit = [], [], [], [], []
    for method in settings['comparators']:
        comparison = external_predictions(parents[method], canonical, method)
        for dataset, nfolds in settings['expected_folds'].items():
            keys = sorted(key for key in canonical if key[0] == dataset)
            failed = [key[1] for key in keys if not (
                main[key]['qualified'] and main[key]['prediction'] is not None
                and comparison[key]['qualified'] and comparison[key]['prediction'] is not None)]
            if failed:
                row = {'dataset': dataset, 'comparator': method, 'complete': False,
                       'expected_folds': nfolds, 'failed_folds': failed,
                       'delta_MSE': None, 'delta_RMSE': None,
                       'successful_only_summary_produced': False}
                failures.append(row)
                effects.append(row)
                continue
            ea, eb, weights, clusters = [], [], [], []
            dataset_rows = []
            for key in keys:
                f = canonical[key]
                a = sample_errors(main[key]['prediction'], f['truth'])
                b = sample_errors(comparison[key]['prediction'], f['truth'])
                ea.extend(a); eb.extend(b); weights.extend(f['weights']); clusters.extend(f['clusters'])
                for i, sample in enumerate(f['ids']):
                    row = {'dataset': dataset, 'fold': key[1], 'sample_id': sample,
                           'unit': f['units'][i], 'cluster': f['clusters'][i],
                           'library_id': f['libraries'][i], 'composition': str(f['groups'][i]),
                           'comparator': method, 'weight': float(f['weights'][i]),
                           'MSE_a': float(a[i]), 'MSE_b': float(b[i]), 'delta_MSE': float(a[i] - b[i])}
                    dataset_rows.append(row)
            seed = int.from_bytes(hashlib.sha256(
                (str(settings['seed']) + '|' + dataset).encode()).digest()[:4], 'big')
            result = pair_summary(ea, eb, weights, clusters, repeats=settings['sensitivity_repeats'], seed=seed)
            for name, value in [('shared_count4', result['RMSE_a']), (method, result['RMSE_b'])]:
                if abs(value - settings['replay_RMSE'][name][dataset]) > settings['replay_tolerance']:
                    raise ValueError('Original macro RMSE replay failed: ' + dataset + '/' + name)
            effects.append({'dataset': dataset, 'comparator': method, 'complete': True,
                            'original_folds': nfolds, **result})
            samples.extend(dataset_rows)
            audit.append({'dataset': dataset, 'comparator': method, 'sample_fold_rows': len(ea),
                          'unique_evaluation_libraries': len({r['library_id'] for r in dataset_rows}),
                          'descriptive_units': len({r['unit'] for r in dataset_rows}),
                          'resampling_clusters': len(set(clusters)),
                          'independent_donors': {'kang': 8, 'baron': 4}.get(dataset),
                          'shared_reference_fits_fixed': True, 'all_original_scores_replayed': True})
            for unit in result['units']:
                deleted = unit['delete_unit_fixed_predictions']
                units.append({'dataset': dataset, 'comparator': method, 'unit': unit['unit'],
                    'weight': unit['original_weight'], 'evaluation_rows': unit['evaluation_rows'],
                    'MSE_a': unit['MSE_a'], 'MSE_b': unit['MSE_b'], 'delta_MSE': unit['delta_MSE'],
                    'delta_RMSE': unit['delta_RMSE'],
                    'delete_unit_delta_MSE': deleted['delta_MSE'] if deleted else None,
                    'delete_unit_delta_RMSE': deleted['delta_RMSE'] if deleted else None,
                    'refitted': False})
    write_json(output / 'paired_effects.json', effects)
    write_json(output / 'unit_identity_audit.json', audit)
    write_json(output / 'failure_summary.json', failures)
    write_rows(output / 'paired_sample_errors.tsv', samples)
    write_rows(output / 'paired_unit_errors.tsv', units)
    write_json(output / 'resampling_manifest.json', {
        'kind': 'fixed_prediction_cluster_weight_sensitivity', 'repeats': settings['sensitivity_repeats'],
        'seed_derivation': 'sha256(seed|dataset) first4 big-endian, shared across comparators',
        'nominal_confidence_intervals': False, 'program_reference_calibration_refitted': False,
        'donor_conditions_kept_together': True, 'evaluation_library_reuse_propagated': True,
        'full_procedure_refitting_completed': False, 'biological_independence_of_folds_claimed': False})
    summary = {'comparisons': len(effects), 'complete_comparisons': sum(r['complete'] for r in effects),
               'all_main_and_comparator_scores_replayed_when_complete': True,
               'fixed_prediction_analysis_only': True, 'full_procedure_CI_completed': False,
               'failures': len(failures), 'expected_original_folds': settings['expected_folds']}
    write_json(output / 'summary.json', summary)
    return summary


def plot_effects(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    effects = json.loads((output / 'paired_effects.json').read_text())
    complete = [r for r in effects if r['complete']]
    if not complete:
        return []
    names = []
    for dataset in ('kang', 'baron', 'cellbench', 'gse220605'):
        records = [r for r in complete if r['dataset'] == dataset]
        if not records:
            continue
        height = 4 if dataset == 'cellbench' else 2.6
        figure, axes = plt.subplots(len(records), 1, figsize=(9, height * len(records)), squeeze=False)
        for ax, record in zip(axes[:, 0], records):
            rows = record['units']
            x = np.arange(len(rows))
            ax.axhline(0, color='0.5', linewidth=.8)
            ax.scatter(x, [r['delta_MSE'] for r in rows], s=25)
            ax.set_xticks(x)
            ax.set_xticklabels([r['unit'] for r in rows], rotation=70, ha='right', fontsize=7)
            ax.set_ylabel('MSE(ours) - MSE(baseline)')
            ax.set_title(dataset + ' / ' + record['comparator'] +
                         ': paired descriptive units; shared reference fits fixed', fontsize=9)
            ax.grid(axis='y', alpha=.2)
        figure.tight_layout()
        for extension in ('png', 'svg'):
            name = 'paired_effects_' + dataset + '.' + extension
            figure.savefig(output / name, dpi=150)
            names.append(name)
        plt.close(figure)
    return names
