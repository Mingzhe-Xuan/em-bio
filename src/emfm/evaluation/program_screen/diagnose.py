"""Descriptive numerical and lineage diagnostics; no refitting or model selection."""
import numpy as np


def diagnose_predictions(rows, fits, type_order):
    lookup = {(row['case_id'], row['method'], row['solver']): row for row in rows}
    if len(lookup) != len(rows):raise ValueError('Unique case/method/solver predictions required')
    cases = sorted({row['case_id'] for row in rows})
    methods = sorted({row['method'] for row in rows})
    solvers = sorted({row['solver'] for row in rows})
    truth = {}
    for row in rows:
        target = np.asarray(row['UMI_source_truth'], float)
        if target.shape != (len(type_order),):raise ValueError('Declared type axis required')
        if row['case_id'] in truth and not np.array_equal(target, truth[row['case_id']]):
            raise ValueError('Identical target and ordered type axis required across methods')
        truth[row['case_id']] = target
    fit_lookup = {fit['fit_id']: fit for fit in fits}
    if len(fit_lookup) != len(fits):raise ValueError('Unique actual fit ids required')
    error_summaries = []
    groups = {'T_cells': ['CD4 T cells', 'CD8 T cells'], 'monocytes': ['CD14+ Monocytes', 'FCGR3A+ Monocytes']}
    for method in methods:
        for solver in solvers:
            selected = [lookup[(case, method, solver)] for case in cases]
            valid = [row for row in selected if row['prediction'] is not None]
            errors = np.array([np.asarray(row['prediction'])-truth[row['case_id']] for row in valid])
            item = {'method': method, 'solver': solver, 'expected_cases': len(cases), 'feasible_cases': len(valid),
                    'converged_cases': sum(row['converged'] for row in selected), 'lineage_diagnostics': {}}
            if valid:
                item['per_type_RMSE'] = dict(zip(type_order, np.sqrt(np.mean(errors**2, axis=0)).tolist()))
                for name, labels in groups.items():
                    if all(label in type_order for label in labels):
                        a, b = [type_order.index(label) for label in labels]
                        item['lineage_diagnostics'][name] = {'sum_RMSE': float(np.sqrt(np.mean((errors[:, a]+errors[:, b])**2))),
                                                             'within_difference_RMSE': float(np.sqrt(np.mean((errors[:, a]-errors[:, b])**2)))}
            error_summaries.append(item)
    numeric = []
    for method in methods:
        pairs = []
        for case in cases:
            em, direct = lookup[(case, method, 'em')], lookup[(case, method, 'direct')]
            if em['prediction'] is None or direct['prediction'] is None:continue
            pairs.append({'case_id': case, 'maximum_composition_difference': float(np.max(np.abs(np.asarray(em['prediction'])-direct['prediction']))),
                          'EM_minus_direct_negative_log_score': em['negative_log_score_per_read']-direct['negative_log_score_per_read'],
                          'both_converged': em['converged'] and direct['converged']})
        numeric.append({'method': method, 'expected_pairs': len(cases), 'returned_pairs': len(pairs), 'pairs': pairs})
    donors = sorted({row['donor'] for row in rows})
    comparisons = []
    for method in ['shared_log_linear', 'shared_convex', 'independent_states']:
        if method not in methods or 'known_condition' not in methods:continue
        for solver in solvers:
            by_donor = []
            for donor in donors:
                donor_cases = [case for case in cases if lookup[(case, method, solver)]['donor'] == donor]
                candidates, references, all_converged = [], [], True
                for case in donor_cases:
                    candidate, reference = lookup[(case, method, solver)], lookup[(case, 'known_condition', solver)]
                    all_converged = all_converged and candidate['converged'] and reference['converged']
                    if candidate['prediction'] is None or reference['prediction'] is None:continue
                    candidates.append(float(np.mean((np.asarray(candidate['prediction'])-truth[case])**2)))
                    references.append(float(np.mean((np.asarray(reference['prediction'])-truth[case])**2)))
                by_donor.append({'donor': donor, 'expected_cases': len(donor_cases), 'paired_feasible_cases': len(candidates),
                                 'all_pairs_converged': all_converged, 'candidate_MSE': float(np.mean(candidates)) if candidates else None,
                                 'matched_reference_MSE': float(np.mean(references)) if references else None,
                                 'candidate_minus_reference_MSE': float(np.mean(candidates)-np.mean(references)) if candidates else None})
            comparisons.append({'method': method, 'solver': solver, 'biological_units': len(donors), 'donors': by_donor})
    failed_gates = []
    response = []
    for row in rows:
        if row['reused_fixed_condition_fit']:continue
        fit = fit_lookup[row['fit_id']]
        if not fit['converged']:
            failed_gates.append({'fit_id': row['fit_id'], 'method': row['method'], 'solver': row['solver'],
                                 'status': fit['status'], 'message': fit.get('message', fit.get('error')),
                                 'iterations': fit.get('iterations'), 'composition_gap': fit.get('composition_frank_wolfe_gap'),
                                 'response_score': fit.get('projected_response_score')})
        if row['method'].startswith('shared_') and row['prediction'] is not None:
            response.append({'case_id': row['case_id'], 'condition': row['condition'], 'method': row['method'], 'solver': row['solver'],
                             'response': fit['response'], 'converged': fit['converged'], 'information': fit['information']})
    return {'scope': 'Post-screen exploratory diagnostics, no refitting, selection, p-values or confidence intervals',
            'cases': len(cases), 'biological_units': len(donors), 'prediction_rows': len(rows), 'actual_fits': len(fits),
            'per_type_and_lineage': error_summaries, 'same_model_solver_pairs': numeric,
            'donor_paired_comparisons': comparisons, 'failed_convergence_gates': failed_gates, 'shared_response_coordinates': response}
