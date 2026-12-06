"""Replay the original conditional target while auditing reference construction."""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from emfm.data.program_benchmark import paired_training_counts, choose_genes, normalized_reference, observed_pool
from emfm.evaluation.program_screen.evaluate import write_json, serializable
from emfm.models.shared_program_deconvolution import ProgramReference, PreparedProgramMixture, ProgramFitSettings, fit_program_mixture
from .profiles import reference_profiles


def run_reference_audit(counts, metadata, gene_symbols, baseline, plan, frozen, output):
    output = Path(output)
    fields = baseline['metadata_fields']
    if len(metadata) != counts.shape[0] or len(gene_symbols) != counts.shape[1] or any(name not in metadata for name in fields.values()):
        raise ValueError('Aligned original matrix/metadata/gene axis required')
    if any(metadata[fields[name]].isna().any() for name in ('donor', 'condition')):
        raise ValueError('Original donor/condition metadata must remain complete')
    missing = metadata[fields['type']].isna().to_numpy()
    policy = baseline['missing_type_policy']
    if policy['mode'] != 'exclude_exact_count' or missing.sum() != policy['expected_excluded_cells']:
        raise ValueError('Exact original labeled-view policy required')
    counts = counts[~missing]
    metadata = metadata.loc[~missing].reset_index(drop=True)
    donors, conditions, labels = [metadata[fields[key]].astype(str).to_numpy() for key in ('donor', 'condition', 'type')]
    cohort = frozen['cohort']
    type_order, condition_order = cohort['retained_types'], cohort['condition_order']
    if sorted(set(donors)) != cohort['donors'] or set(conditions) != set(condition_order):
        raise ValueError('Every original donor and condition required')
    original_cases = {row['case_id']: row for row in frozen['cases']}
    original_predictions = {(row['case_id'], row['solver']): row for row in frozen['predictions'] if row['method'] == 'known_condition'}
    settings = replace(ProgramFitSettings(**plan['fit_settings']), response_bounds=(0., 0.))
    rows, fits, cases, reference_audits = [], [], [], []
    started = perf_counter()
    with (output/'fit-traces.jsonl').open('x') as trace_stream, (output/'predictions.jsonl').open('x') as prediction_stream:
        for donor in cohort['donors']:
            training, training_audit = paired_training_counts(counts, donors, conditions, labels, held_out=donor,
                                                              condition_order=condition_order, type_order=type_order)
            genes, selection = choose_genes(training, **baseline['gene_selection'])
            if not np.array_equal(genes, frozen['references'][donor]['selected_gene_positions']):
                raise ValueError('Original training-only selected gene positions must replay exactly')
            exact_original = normalized_reference(training, genes, pseudocount=baseline['reference_pseudocount'])
            markers = {marker: bool(np.any(np.asarray(gene_symbols)[genes] == marker)) for marker in plan['marker_symbols']}
            for state, condition in enumerate(condition_order):
                indices = [np.flatnonzero((donors == donor) & (conditions == condition) & (labels == label)) for label in type_order]
                observed, truth = observed_pool(counts, indices, genes)
                case_id = donor+'|'+condition
                old_case = original_cases[case_id]
                target = truth['UMI_source_proportions']
                if (old_case['types'] != type_order or int(observed.sum()) != old_case['observed_UMIs']
                        or not np.array_equal(target, old_case['UMI_source_proportions'])):
                    raise ValueError('Original observed pool and conditional UMI truth must be unchanged')
                source = np.stack([np.asarray(counts[index][:, genes].sum(axis=0)).ravel() for index in indices]).T
                cases.append({'case_id': case_id, 'donor': donor, 'condition': condition, 'types': type_order,
                              'UMI_source_truth': target, 'observed_UMIs': int(observed.sum()), 'selected_genes': len(genes)})
                for variant in plan['variants']:
                    oracle = variant['reference_source'] == 'held_out_type_profiles'
                    if oracle == variant['deployable_reference'] or variant['reference_source'] not in ('training_only', 'held_out_type_profiles'):
                        raise ValueError('Explicit honest oracle/deployable classification required')
                    raw = source[None, :, :] if oracle else training[:, state][:, genes, :]
                    profiles, ref_audit = reference_profiles(raw, prior_kind=variant['prior_kind'], prior_mass=variant['prior_mass'])
                    if variant['name'] == 'training_per_gene_0p5':
                        if not np.allclose(profiles, exact_original[state], rtol=0, atol=1e-14):
                            raise ValueError('Original reference normalization must replay')
                        profiles = exact_original[state]
                    reference_audits.append({'case_id': case_id, 'variant': variant['name'], 'oracle': oracle,
                                             'training_donors': training_audit['training_donors'] if not oracle else [],
                                             'selected_marker_presence': markers, **ref_audit})
                    prepared = PreparedProgramMixture(observed, ProgramReference(profiles, profiles))
                    for solver in plan['solvers']:
                        fit_id = case_id+'|'+variant['name']+'|'+solver
                        try:
                            fit = fit_program_mixture(prepared, solver=solver, settings=settings, initial_response=0.)
                            error = fit['weights']-target
                            row = {'fit_id': fit_id, 'case_id': case_id, 'donor': donor, 'condition': condition,
                                   'variant': variant['name'], 'solver': solver, 'oracle': oracle,
                                   'deployable_reference': variant['deployable_reference'], 'prediction': fit['weights'],
                                   'UMI_source_truth': target, 'RMSE': float(np.sqrt(np.mean(error**2))),
                                   'MAE': float(np.mean(np.abs(error))), 'converged': fit['converged'], 'status': fit['status']}
                            if variant['name'] == 'training_per_gene_0p5':
                                original = original_predictions[(case_id, solver)]
                                replay_gap = float(np.max(np.abs(fit['weights']-original['prediction'])))
                                objective_gap = abs(fit['negative_log_score_per_read']-original['negative_log_score_per_read'])
                                if replay_gap > plan['original_replay_weight_tolerance'] or objective_gap > plan['original_replay_objective_tolerance']:
                                    raise AssertionError('Original matched fixed-reference prediction/objective must replay')
                                row.update(original_replay_maximum_weight_gap=replay_gap, original_replay_objective_gap=objective_gap)
                        except (ValueError, FloatingPointError, RuntimeError) as error:
                            fit = {'converged': False, 'status': 'fit_exception', 'error': type(error).__name__+': '+str(error)}
                            row = {'fit_id': fit_id, 'case_id': case_id, 'donor': donor, 'condition': condition,
                                   'variant': variant['name'], 'solver': solver, 'oracle': oracle,
                                   'deployable_reference': variant['deployable_reference'], 'prediction': None,
                                   'UMI_source_truth': target, 'RMSE': None, 'MAE': None, 'converged': False, 'status': fit['status']}
                        fits.append({'fit_id': fit_id, **fit});rows.append(row)
                        trace_stream.write(json.dumps(fits[-1], default=serializable, allow_nan=False)+'\n');trace_stream.flush()
                        prediction_stream.write(json.dumps(row, default=serializable, allow_nan=False)+'\n');prediction_stream.flush()
                print(json.dumps({'case_complete': case_id, 'fit_calls': len(fits)}), flush=True)
    if (len(cases), len(fits), len(rows)) != (plan['expected_pools'], plan['expected_fit_calls'], plan['expected_prediction_rows']):
        raise ValueError('Every frozen pool/variant/solver attempt must be retained')
    write_json(output/'cases.json', cases)
    write_json(output/'reference-diagnostics.json', reference_audits)
    metrics = []
    for variant in plan['variants']:
        for solver in plan['solvers']:
            selected = [row for row in rows if row['variant'] == variant['name'] and row['solver'] == solver]
            valid = [row for row in selected if row['prediction'] is not None]
            errors = np.array([np.asarray(row['prediction'])-row['UMI_source_truth'] for row in valid])
            item = {'variant': variant['name'], 'solver': solver, 'deployable_reference': variant['deployable_reference'],
                    'oracle': variant['reference_source'] == 'held_out_type_profiles', 'expected_pools': len(cases),
                    'returned_rows': len(selected), 'feasible_predictions': len(valid), 'converged_pools': sum(r['converged'] for r in selected),
                    'RMSE_all_feasible': float(np.sqrt(np.mean(errors**2))) if len(valid) else None,
                    'per_type_RMSE': dict(zip(type_order, np.sqrt(np.mean(errors**2, axis=0)).tolist())) if len(valid) else {},
                    'all_convergence_gates_passed': len(valid) == len(cases) and all(r['converged'] for r in selected)}
            metrics.append(item)
    summary = {'scope': plan['scope'], 'observed_pools': len(cases), 'actual_fits': len(fits), 'prediction_rows': len(rows),
               'biological_units': len(cohort['donors']), 'types': type_order, 'metrics': metrics,
               'oracle_is_not_deployable': True, 'original_gene_axes_and_conditional_targets_preserved': True,
               'no_prior_selected_by_target_truth': True, 'seconds': perf_counter()-started}
    write_json(output/'summary.json', summary)
    return summary
