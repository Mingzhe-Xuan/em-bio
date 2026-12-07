"""Numerical failure evidence only; no target-error selection or new fitting."""
from collections import Counter
import math


def inspect_native_trace(records):
    methods=Counter();failed=Counter();failures=[];seen=set();successful_gaps=[]
    for row in records:
        key=(row['geometry'],row['sample_id'],row['method'])
        if key in seen:raise ValueError('Duplicate native fit identity')
        seen.add(key);method=row['method'];fit=row['fit'];methods[method]+=1
        if not isinstance(fit['converged'],bool):raise ValueError('Explicit convergence state required')
        if not fit['converged']:failed[method]+=1
        if method!='affine_cone':continue
        gap=fit.get('global_objective_error_upper_bound_per_read')
        if fit['converged']:
            if gap is None or not math.isfinite(gap):raise ValueError('Finite gap required for certified cone fit')
            successful_gaps.append(gap);continue
        steps=fit.get('linear_oracle_steps',[]);history=fit.get('objective_history_per_read',[])
        gaps=[s['gap'] for s in steps if s.get('gap') is not None and math.isfinite(s['gap'])]
        residuals=[s['dual_residual_norm'] for s in steps if s.get('dual_residual_norm') is not None and math.isfinite(s['dual_residual_norm'])]
        failures.append({'geometry':row['geometry'],'sample_id':row['sample_id'],'status':fit['status'],
            'likelihood_certified':fit.get('likelihood_certified'),'type_identified':fit.get('identification',{}).get('type_identified'),
            'initial_objective':fit.get('initial_objective'),'final_objective':fit.get('negative_log_score_per_read'),
            'reported_global_gap':gap,'linear_oracle_calls':len(steps),'first_oracle':steps[0] if steps else None,'last_oracle':steps[-1] if steps else None,
            'smallest_oracle_gap':min(gaps) if gaps else None,'smallest_dual_residual_norm':min(residuals) if residuals else None,
            'largest_proper_objective_increment':max((b-a for a,b in zip(history,history[1:])),default=None),
            'optimizer_trials':fit.get('optimizer_trials',[]),'final_span_coordinates':fit.get('span_coordinates'),
            'minimum_type_gene_contribution':fit.get('minimum_type_gene_contribution'),'mass_error':fit.get('mass_error')})
    if not seen:raise ValueError('Nonempty complete native trace required')
    return {'trace_rows':len(seen),'fit_rows_by_method':dict(methods),'failed_rows_by_method':dict(failed),
        'failed_cone_rows':len(failures),'largest_successful_cone_gap':max(successful_gaps) if successful_gaps else None,
        'failures':failures,'new_fits':0,'target_truth_used':False,'is_accuracy_comparison':False}
