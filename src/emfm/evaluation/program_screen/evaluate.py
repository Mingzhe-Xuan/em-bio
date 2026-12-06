"""Evaluate observed held-out donor pools without choosing models by target truth."""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from emfm.data.program_benchmark import paired_training_counts, choose_genes, normalized_reference, observed_pool
from emfm.models.shared_program_deconvolution import ProgramReference, PreparedProgramMixture, ProgramFitSettings, fit_program_mixture


def serializable(value):
    if isinstance(value, np.ndarray):return value.tolist()
    if isinstance(value, np.generic):return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=serializable, allow_nan=False))


def run_screen(counts, metadata, plan, output):
    output = Path(output)
    fields = plan['metadata_fields']
    if len(metadata) != counts.shape[0] or any(name not in metadata for name in fields.values()):
        raise ValueError('Aligned declared metadata required before any fitting')
    if any(metadata[fields[name]].isna().any() for name in ('donor', 'condition')):
        raise ValueError('Donor and condition metadata must always be complete')
    raw_cells = len(metadata)
    missing_type = metadata[fields['type']].isna().to_numpy()
    missing_policy = plan.get('missing_type_policy', {'mode': 'error'})
    if missing_policy['mode'] == 'error':
        if missing_type.any():raise ValueError('Strict protocol rejects any missing type before fitting')
    elif missing_policy['mode'] == 'exclude_exact_count':
        if int(missing_type.sum()) != missing_policy['expected_excluded_cells']:
            raise ValueError('Exact previously audited missing-type count required')
        counts = counts[~missing_type]
        metadata = metadata.loc[~missing_type].reset_index(drop=True)
    else:
        raise ValueError('Explicit supported missing-type policy required')
    donors, conditions, labels = [metadata[fields[name]].astype(str).to_numpy() for name in ('donor', 'condition', 'type')]
    donor_order = sorted(set(donors))
    condition_order = plan['condition_order']
    if len(donor_order) != plan['expected_donors'] or set(conditions) != set(condition_order):
        raise ValueError('Predeclared complete donor count and exact condition labels required')
    support = {label: [[int(((donors == donor) & (conditions == condition) & (labels == label)).sum())
                        for condition in condition_order] for donor in donor_order] for label in sorted(set(labels))}
    type_order = [label for label, sizes in support.items() if np.min(sizes) >= plan['minimum_source_cells']]
    if len(type_order) < 2:
        raise ValueError('At least two types must pass the frozen support rule')
    write_json(output/'cohort.json', {'donors': donor_order, 'condition_order': condition_order, 'retained_types': type_order,
                                    'support': support, 'excluded_types': sorted(set(labels)-set(type_order)),
                                    'raw_cells': raw_cells, 'missing_type_cells': int(missing_type.sum()),
                                    'missing_type_policy': missing_policy, 'labeled_view_cells': len(metadata),
                                    'physical_bulk_truth': False, 'RNA_yield_calibrated': False})
    settings = ProgramFitSettings(**plan['fit_settings'])
    fixed_settings = replace(settings, response_bounds=(0., 0.))
    rows, fits, cases = [], [], []
    started = perf_counter()
    with (output/'fit-traces.jsonl').open('x') as trace_stream, (output/'predictions.jsonl').open('x') as prediction_stream:
        for donor in donor_order:
            preparation_started = perf_counter()
            training, training_audit = paired_training_counts(counts, donors, conditions, labels, held_out=donor,
                                                              condition_order=condition_order, type_order=type_order)
            genes, selection = choose_genes(training, **plan['gene_selection'])
            baseline, stimulated = normalized_reference(training, genes, pseudocount=plan['reference_pseudocount'])
            references = {family: ProgramReference(baseline, stimulated, family=family) for family in plan['families']}
            shared_references = {'shared_log_linear': references['log_linear'], 'shared_convex': references['shared_convex']}
            fixed = {'fixed_ctrl': baseline, 'fixed_stim': stimulated,
                     'independent_states': np.concatenate([baseline, stimulated], axis=1)}
            preparation_seconds = perf_counter()-preparation_started
            write_json(output/('reference-'+donor+'.json'), {**training_audit, **selection, 'selected_gene_positions': genes,
                                                            'reference_preparation_seconds': preparation_seconds})
            for state, condition in enumerate(condition_order):
                indices = [np.flatnonzero((donors == donor) & (conditions == condition) & (labels == label)) for label in type_order]
                observed, truth = observed_pool(counts, indices, genes)
                case_id = donor+'|'+condition
                target = truth['UMI_source_proportions']
                case = {'case_id': case_id, 'donor': donor, 'condition': condition, 'types': type_order,
                        'selected_genes': len(genes), 'observed_UMIs': int(observed.sum()), **truth}
                cases.append(case)
                case_predictions = {}
                for name in [*fixed, *shared_references]:
                    reference = (ProgramReference(fixed[name], fixed[name]) if name in fixed else shared_references[name])
                    prepared = PreparedProgramMixture(observed, reference)
                    for solver in plan['solvers']:
                        fit_id = case_id+'|'+name+'|'+solver
                        fit_started = perf_counter()
                        try:
                            fit = fit_program_mixture(prepared, solver=solver, settings=fixed_settings if name in fixed else settings,
                                                      initial_response=0. if name in fixed else plan['initial_response'])
                            prediction = fit['weights']
                            if name == 'independent_states':prediction = prediction[:len(type_order)]+prediction[len(type_order):]
                            error = prediction-target
                            row = {'fit_id': fit_id, 'case_id': case_id, 'donor': donor, 'condition': condition,
                                   'method': name, 'solver': solver, 'prediction': prediction, 'UMI_source_truth': target,
                                   'RMSE': float(np.sqrt(np.mean(error**2))), 'MAE': float(np.mean(np.abs(error))),
                                   'converged': fit['converged'], 'status': fit['status'],
                                   'negative_log_score_per_read': fit['negative_log_score_per_read'],
                                   'response': fit['response'] if name not in fixed else None,
                                   'wall_fit_seconds': perf_counter()-fit_started, 'reused_fixed_condition_fit': False}
                        except (ValueError, FloatingPointError, RuntimeError) as error:
                            fit = {'status': 'fit_exception', 'converged': False, 'error': type(error).__name__+': '+str(error)}
                            row = {'fit_id': fit_id, 'case_id': case_id, 'donor': donor, 'condition': condition,
                                   'method': name, 'solver': solver, 'prediction': None, 'UMI_source_truth': target,
                                   'RMSE': None, 'MAE': None, 'converged': False, 'status': fit['status'],
                                   'wall_fit_seconds': perf_counter()-fit_started, 'reused_fixed_condition_fit': False}
                        fits.append({'fit_id': fit_id, **fit})
                        trace_stream.write(json.dumps(fits[-1], default=serializable, allow_nan=False)+'\n');trace_stream.flush()
                        rows.append(row);case_predictions[(name, solver)] = row
                        prediction_stream.write(json.dumps(row, default=serializable, allow_nan=False)+'\n');prediction_stream.flush()
                for solver in plan['solvers']:
                    alias = {**case_predictions[('fixed_ctrl' if state == 0 else 'fixed_stim', solver)],
                             'method': 'known_condition', 'reused_fixed_condition_fit': True}
                    rows.append(alias)
                    prediction_stream.write(json.dumps(alias, default=serializable, allow_nan=False)+'\n');prediction_stream.flush()
                print(json.dumps({'case_complete': case_id, 'fit_calls': len(fits), 'prediction_rows': len(rows)}), flush=True)
    write_json(output/'cases.json', cases)
    if (len(cases), len(fits), len(rows)) != (plan['expected_observed_pools'], plan['expected_fit_calls'], plan['expected_prediction_rows']):
        raise ValueError('Frozen complete pool/fit/prediction denominators required')
    metrics = []
    for name in plan['controls']:
        for solver in plan['solvers']:
            selected = [row for row in rows if row['method'] == name and row['solver'] == solver]
            if len(selected) != len(cases):
                raise ValueError('Every declared method must retain every observed pool')
            valid = [row for row in selected if row['prediction'] is not None]
            squared = [np.mean((np.asarray(row['prediction'])-row['UMI_source_truth'])**2) for row in valid]
            item = {'method': name, 'solver': solver, 'expected_pools': len(cases), 'returned_rows': len(selected),
                    'feasible_predictions': len(valid), 'converged_pools': sum(row['converged'] for row in selected),
                    'RMSE_all_feasible_predictions': float(np.sqrt(np.mean(squared))) if squared else None,
                    'MAE_all_feasible_predictions': float(np.mean([row['MAE'] for row in valid])) if valid else None,
                    'all_predictions_and_convergence_gates_passed': len(valid) == len(cases) and all(row['converged'] for row in selected),
                    'median_wall_fit_seconds': float(np.median([row['wall_fit_seconds'] for row in selected]))}
            metrics.append(item)
    summary = {'observed_pools': len(cases), 'fit_calls': len(fits), 'prediction_rows': len(rows),
               'retained_types': type_order, 'independent_biological_units': len(donor_order), 'metrics': metrics,
               'seconds': perf_counter()-started, 'scope': plan['scope'], 'physical_bulk_truth': False,
               'cell_number_proportions_estimated': False, 'target_truth_used_for_selection': False,
               'incomplete_or_unconverged_accuracy_is_not_a_winner_claim': True}
    write_json(output/'summary.json', summary)
    return summary
