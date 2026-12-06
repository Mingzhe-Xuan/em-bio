"""Complete-donor summaries, including failures and each leave-one-donor-out view."""
import numpy as np


def summarize(rows,fits,cases,plan,donors,types):
    by_id={(r['case_id'],r['method']):r for r in rows};metrics=[]
    for method in plan['methods']:
        selected=[r for r in rows if r['method']==method];valid=[r for r in selected if r['prediction'] is not None]
        def mse(subset):
            return float(np.mean([(np.asarray(r['prediction'])-r['UMI_source_truth'])**2 for r in subset])) if subset else None
        donor_metrics=[]
        control=plan['gate_methods'].get(method)
        for donor in donors:
            subset=[r for r in valid if r['donor']==donor]
            comparisons={}
            for label,name in [('free','strict_free'),('sign_control',control)]:
                pairs=[(r,by_id[(r['case_id'],name)]) for r in subset] if name else []
                pairs=[(a,b) for a,b in pairs if b['prediction'] is not None]
                comparisons['MSE_difference_vs_'+label]=float(np.mean([a['RMSE']**2-b['RMSE']**2 for a,b in pairs])) if len(pairs)==len(subset) and pairs else None
            donor_metrics.append({'donor':donor,'feasible_pools':len(subset),'MSE':mse(subset),**comparisons})
        timing=[r['attempt_wall_seconds'] for r in fits if r['method']==method]
        metric={'method':method,'expected_pools':len(selected),'feasible_predictions':len(valid),'converged_pools':sum(r['converged'] for r in selected),
            'RMSE_all_feasible':float(np.sqrt(mse(valid))) if valid else None,'donors':donor_metrics,
            'per_type_RMSE':{label:float(np.sqrt(np.mean([(np.asarray(r['prediction'])-r['UMI_source_truth'])[i]**2 for r in valid]))) if valid else None for i,label in enumerate(types)},
            'per_condition_RMSE':{condition:float(np.sqrt(mse(subset))) if subset else None for condition in sorted({r['condition'] for r in cases}) for subset in [[r for r in valid if r['condition']==condition]]},
            'leave_one_donor_out':[{'excluded_donor':donor,'remaining_feasible_pools':len(subset),'RMSE':float(np.sqrt(mse(subset))) if subset else None} for donor in donors for subset in [[r for r in valid if r['donor']!=donor]]],
            'total_attempt_seconds':float(sum(timing)),'median_attempt_seconds':float(np.median(timing)),
            'donor_effect_median_vs_free':float(np.median(differences)) if (differences:=[r['MSE_difference_vs_free'] for r in donor_metrics if r['MSE_difference_vs_free'] is not None]) else None}
        metrics.append(metric)
    agreement=[]
    for case in cases:
        a,b=[by_id[(case['case_id'],method)] for method in ['mean_ecme','mean_direct']]
        agreement.append({'case_id':case['case_id'],'both_predictions_available':a['prediction'] is not None and b['prediction'] is not None,
            'absolute_MAP_difference':abs(a['penalized_objective_per_read']-b['penalized_objective_per_read']) if a['prediction'] is not None and b['prediction'] is not None else None,
            'maximum_type_fraction_difference':float(np.max(np.abs(np.asarray(a['prediction'])-b['prediction']))) if a['prediction'] is not None and b['prediction'] is not None else None})
    all_free=all(by_id[(r['case_id'],'strict_free')]['converged'] for r in cases)
    objectives_agree=all(r['absolute_MAP_difference'] is not None and r['absolute_MAP_difference']<=plan['MAP_agreement_tolerance'] for r in agreement)
    gates=[]
    for metric in metrics:
        if metric['method'] not in plan['gate_methods']:continue
        better_free=sum(r['MSE_difference_vs_free'] is not None and r['MSE_difference_vs_free']<0 for r in metric['donors'])
        better_sign=sum(r['MSE_difference_vs_sign_control'] is not None and r['MSE_difference_vs_sign_control']<0 for r in metric['donors'])
        base=metric['feasible_predictions']==plan['expected_pools'] and metric['converged_pools']>=plan['minimum_converged_pools'] and better_free>=plan['required_improved_donors'] and better_sign>=plan['required_improved_donors'] and all_free
        gates.append({'method':metric['method'],'primary':metric['method']==plan['primary_method'],'donors_better_than_strict_free':better_free,
            'donors_better_than_own_sign_control':better_sign,'all_strict_free_certificates':all_free,
            'all_primary_ECME_direct_MAP_agreement':objectives_agree,'passes_exploratory_gate':bool(base and (objectives_agree or metric['method']!='mean_ecme'))})
    return {'metrics':metrics,'exploratory_gates':gates,'ECME_direct_agreement':agreement,'all_strict_free_certificates':all_free,
        'all_primary_ECME_direct_MAP_agreement':objectives_agree,'fit_exceptions':sum(f['status']=='fit_exception' for f in fits),
        'inner_solver_calls':sum(f.get('inner_solver_calls',0) for f in fits),'known_inner_objective_evaluations':sum(f.get('known_inner_objective_evaluations',0) for f in fits),
        'unknown_inner_cost_steps':sum(f.get('unknown_inner_cost_steps',0) for f in fits),'unknown_Q_cost_steps':sum(f.get('unknown_Q_cost_steps',0) for f in fits)}
