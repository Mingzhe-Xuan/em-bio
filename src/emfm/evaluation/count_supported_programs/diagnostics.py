"""Read-only source-fit failure classification; no refitting or query selection."""
from collections import Counter


def fit_diagnostic(fit):
    trials = fit.get('trials', [])
    rows = [{k:t.get(k) for k in ('start', 'converged', 'EM_fixed_point_passed',
            'all_hard_programs_present', 'iterations', 'objective_per_source_RNA',
            'parameter_change', 'seconds')} for t in trials]
    if fit.get('converged'):
        reason = 'qualified'
    elif fit.get('error'):
        reason = 'source_fit_exception'
    elif not trials:
        reason = 'missing_trial_evidence'
    elif not any(t.get('EM_fixed_point_passed') is True for t in trials):
        reason = 'no_start_passed_EM_fixed_point'
    elif not any(t.get('all_hard_programs_present') is True for t in trials):
        reason = 'all_starts_have_empty_hard_programs'
    elif not any(t.get('EM_fixed_point_passed') is True and
                 t.get('all_hard_programs_present') is True for t in trials):
        reason = 'no_start_passed_both_EM_and_hard_partition'
    else:
        reason = 'inconsistent_or_unreported_fit_gate'
    return {'qualified':bool(fit.get('converged')), 'reason':reason,
            'status':fit.get('status'), 'error':fit.get('error'),
            'selected_start':fit.get('selected_start'), 'trials':rows,
            'uninformative_genes':fit.get('uninformative_genes'),
            'mean_gene_posterior_entropy':fit.get('mean_gene_posterior_entropy')}


def summarize_source_validation(records):
    records = list(records); directions = []; unavailable = []
    for record in records:
        validation = record['validation']
        if not validation['directions']:
            unavailable.append({'geometry':record.get('geometry'), 'source':record.get('source'),
                                'split_audit':validation.get('split_audit')})
        for row in validation['directions']:
            fit = fit_diagnostic(row.get('training_count_fit', {}))
            scores = row.get('scores', {})
            directions.append({'geometry':record.get('geometry'), 'source':record.get('source'),
                'direction':row['direction'], 'all_scores_qualified':bool(row.get('eligible')),
                'source_fit':fit, 'direction_error':row.get('error'),
                'score_qualification':{k:{'eligible':bool(v.get('eligible')), 'error':v.get('error')}
                                       for k,v in scores.items()}})
    return {'source_geometries':len(records), 'unavailable_geometries':unavailable,
            'directions':len(directions),
            'qualified_source_fits':sum(d['source_fit']['qualified'] for d in directions),
            'qualified_all_scores':sum(d['all_scores_qualified'] for d in directions),
            'source_fit_reason_counts':dict(Counter(d['source_fit']['reason'] for d in directions)),
            'direction_diagnostics':directions, 'new_fits':0, 'query_method_selection':False,
            'source_fit_failure_proves_biological_misspecification':False}
