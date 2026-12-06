"""Full donor/control gates for two source-count smoothing settings."""
import numpy as np


def summarize(rows,fits,source_fits,plan):
    metrics=[];gates=[];lookup={(r['dataset'],r['case_id'],r['method']):r for r in rows}
    for dataset,rule in plan['datasets'].items():
        cohort=[r for r in rows if r['dataset']==dataset];donors=sorted({r['donor'] for r in cohort})
        by_method={}
        for method in plan['methods']:
            selected=[r for r in cohort if r['method']==method];valid=[r for r in selected if r['prediction'] is not None]
            def mse(subset):return float(np.mean([(np.asarray(r['prediction'])-r['UMI_source_truth'])**2 for r in subset])) if subset else None
            controls=plan['primary_controls'].get(method,['raw_free','log_mean_ecme']);effects=[]
            for donor in donors:
                subset=[r for r in valid if r['donor']==donor];differences={}
                for control in controls:
                    pairs=[(r,lookup[(dataset,r['case_id'],control)]) for r in subset]
                    differences[control]=float(np.mean([a['RMSE']**2-b['RMSE']**2 for a,b in pairs])) if pairs and all(b['prediction'] is not None for a,b in pairs) else None
                effects.append({'donor':donor,'feasible_pools':len(subset),'MSE':mse(subset),'MSE_differences_vs_controls':differences})
            metric={'dataset':dataset,'method':method,'expected_pools':rule['expected_pools'],'feasible_predictions':len(valid),'converged_pools':sum(r['converged'] for r in selected),
                'RMSE_all_feasible':float(np.sqrt(mse(valid))) if valid else None,'donors':effects,
                'total_target_attempt_seconds':sum(f['attempt_wall_seconds'] for f in fits if f['dataset']==dataset and f['method']==method),
                'per_type_RMSE':{label:float(np.sqrt(np.mean([(np.asarray(r['prediction'])-r['UMI_source_truth'])[i]**2 for r in valid]))) if valid else None for i,label in enumerate(selected[0]['types'])},
                'leave_one_donor_out':[{'excluded_donor':donor,'RMSE':float(np.sqrt(mse(subset))) if subset else None} for donor in donors for subset in [[r for r in valid if r['donor']!=donor]]]}
            metrics.append(metric);by_method[method]=metric
        for primary,controls in plan['primary_controls'].items():
            metric=by_method[primary];pseudo=plan['methods'][primary]['source_pseudocount'];direct=plan['direct_comparisons'][primary]
            differences=[]
            for case_id in sorted({r['case_id'] for r in cohort}):
                a,b=[lookup[(dataset,case_id,method)] for method in [primary,direct]]
                differences.append(abs(a['penalized_objective_per_read']-b['penalized_objective_per_read']) if a['prediction'] is not None and b['prediction'] is not None else None)
            source=[r for r in source_fits if r['dataset']==dataset and r['pseudocount']==pseudo]
            certified_source=len(source)==rule['expected_pools'] and all(r['converged'] for r in source)
            baseline=by_method['raw_free']['converged_pools']==rule['expected_pools']
            wins={control:sum(r['MSE_differences_vs_controls'][control] is not None and r['MSE_differences_vs_controls'][control]<0 for r in metric['donors']) for control in controls}
            agree=all(v is not None and v<=plan['MAP_agreement_tolerance'] for v in differences)
            gates.append({'dataset':dataset,'method':primary,'source_pseudocount':pseudo,'donors_improved_vs_controls':wins,'all_source_count_fits_converged':certified_source,
                'all_strict_free_certificates':baseline,'all_ECME_direct_MAP_agree':agree,'maximum_MAP_difference':max(differences) if all(v is not None for v in differences) else None,
                'passes_development_gate':bool(metric['feasible_predictions']==rule['expected_pools'] and metric['converged_pools']>=rule['minimum_converged_pools'] and certified_source and baseline and agree and all(v>=rule['required_improved_donors'] for v in wins.values()))})
    return {'metrics':metrics,'development_gates':gates,'all_development_gates_pass':all(r['passes_development_gate'] for r in gates)}
