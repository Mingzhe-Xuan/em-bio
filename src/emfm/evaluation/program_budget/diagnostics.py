"""Read-only mechanism summaries; real traces are processed only in Slurm."""
import numpy as np


def summarize(records, summary):
    groups = {}
    for record in records:
        fit = record['fit']; key = (record['dataset'], record['method'])
        row = groups.setdefault(key, {'dataset':key[0], 'method':key[1], 'cases':0,
            'qualified':0, 'likelihood_qualified':0, 'readout_qualified':0, 'fit_exceptions':0,
            'maximum_outer_width':0., 'maximum_accepted_witness_difference':0.,
            'maximum_likelihood_gap_per_read':0.})
        row['cases'] += 1
        row['qualified'] += bool(fit['converged'])
        row['likelihood_qualified'] += bool(fit.get('likelihood_converged', False))
        row['readout_qualified'] += bool(fit.get('readout', {}).get('converged', False))
        row['fit_exceptions'] += fit['status'] == 'fit_exception'
        for name in ('maximum_outer_width','maximum_accepted_witness_difference'):
            row[name] = max(row[name], fit.get('readout', {}).get(name, 0.))
        row['maximum_likelihood_gap_per_read'] = max(row['maximum_likelihood_gap_per_read'], fit.get('global_convex_gap_per_read', 0.))
    mechanisms = []
    datasets = sorted({r['dataset'] for r in summary['frozen_witnesses']})
    for dataset in datasets:
        witness = [r['maximum_single_block_RNA_witness_difference'] for r in summary['frozen_witnesses'] if r['dataset']==dataset]
        transfer = [r for r in summary['posthoc_budget_transfer'] if r['dataset']==dataset]
        mechanisms.append({'dataset':dataset, 'frozen_points':len(witness),
            'frozen_points_with_accepted_RNA_witness_above_1e_minus7':sum(x>1e-7 for x in witness),
            'maximum_frozen_single_block_RNA_witness_difference':max(witness, default=0.),
            'median_frozen_single_block_RNA_witness_difference':float(np.median(witness)) if witness else None,
            'posthoc_query_cases':len(transfer), 'posthoc_cases_with_budget_violation':sum(r['outside_entries']>0 for r in transfer),
            'posthoc_budget_violations':sum(r['outside_entries'] for r in transfer),
            'posthoc_budget_entries':sum(r['total_entries'] for r in transfer),
            'maximum_posthoc_budget_violation':max((r['maximum_violation'] for r in transfer), default=0.),
            'query_type_labels_used_for_inference':False})
    return {'fit_diagnostics':list(groups.values()), 'mechanisms':mechanisms,
            'new_fits':0, 'parameters_changed':False, 'method_selection':False,
            'outer_bound_failure_alone_proves_ambiguity':False}
