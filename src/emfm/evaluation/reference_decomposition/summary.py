"""All donor effects under stronger frozen controls; no independent claim."""
import numpy as np


def summarize(rows,fits,plan):
    metrics=[];gates=[];lookup={(r['dataset'],r['case_id'],r['method']):r for r in rows}
    for dataset,rule in plan['datasets'].items():
        cohort=[r for r in rows if r['dataset']==dataset];donors=sorted({r['donor'] for r in cohort});agreements=[]
        for case_id in sorted({r['case_id'] for r in cohort}):
            a,b=[lookup[(dataset,case_id,method)] for method in ['residual_ecme','residual_direct']]
            agreements.append(abs(a['penalized_objective_per_read']-b['penalized_objective_per_read']) if a['prediction'] is not None and b['prediction'] is not None else None)
        baselines=all(r['converged'] for r in cohort if r['method'] in ['raw_free','residual_free','mismatched_free'])
        for method in plan['methods']:
            selected=[r for r in cohort if r['method']==method];valid=[r for r in selected if r['prediction'] is not None]
            def mse(subset):return float(np.mean([(np.asarray(r['prediction'])-r['UMI_source_truth'])**2 for r in subset])) if subset else None
            effects=[]
            for donor in donors:
                subset=[r for r in valid if r['donor']==donor];comparisons={}
                for control in plan['controls']:
                    pairs=[(r,lookup[(dataset,r['case_id'],control)]) for r in subset]
                    comparisons[control]=float(np.mean([a['RMSE']**2-b['RMSE']**2 for a,b in pairs])) if pairs and all(b['prediction'] is not None for a,b in pairs) else None
                effects.append({'donor':donor,'feasible_pools':len(subset),'MSE':mse(subset),'MSE_differences':comparisons})
            relevant=[f for f in fits if f['dataset']==dataset and f['method']==method]
            metric={'dataset':dataset,'method':method,'feasible_predictions':len(valid),'converged_pools':sum(r['converged'] for r in selected),
                'RMSE_all_feasible':float(np.sqrt(mse(valid))) if valid else None,'donors':effects,'total_attempt_seconds':sum(f['attempt_wall_seconds'] for f in relevant),
                'leave_one_donor_out':[{'excluded_donor':d,'RMSE':float(np.sqrt(mse(subset))) if subset else None} for d in donors for subset in [[r for r in valid if r['donor']!=d]]],
                'per_type_RMSE':{label:float(np.sqrt(np.mean([(np.asarray(r['prediction'])-r['UMI_source_truth'])[i]**2 for r in valid]))) if valid else None for i,label in enumerate(selected[0]['types'])}}
            metrics.append(metric)
            if method=='residual_ecme':
                wins={control:sum(r['MSE_differences'][control] is not None and r['MSE_differences'][control]<0 for r in effects) for control in plan['controls']}
                agree=all(v is not None and v<=plan['MAP_agreement_tolerance'] for v in agreements)
                gates.append({'dataset':dataset,'primary_method':method,'donors_improved_vs_controls':wins,'all_three_free_families_certified':baselines,
                    'all_ECME_direct_MAP_agree':agree,'maximum_MAP_difference':max(agreements) if all(v is not None for v in agreements) else None,
                    'passes_development_gate':bool(len(valid)==rule['expected_pools'] and metric['converged_pools']>=rule['minimum_converged_pools'] and baselines and agree and all(v>=rule['required_improved_donors'] for v in wins.values()))})
    return {'metrics':metrics,'development_gates':gates,'both_development_gates_pass':all(r['passes_development_gate'] for r in gates)}
