"""Per-donor cross-half scores under frozen rank and pseudocount controls."""
import numpy as np


def summarize(rows,plan):
    metrics=[];gates=[]
    lookup={(r['dataset'],r['case_id'],r['pseudocount'],r['split_seed'],r['direction'],r['method']):r for r in rows}
    for dataset,rule in plan['datasets'].items():
        for pseudo in plan['pseudocounts']:
            cohort=[r for r in rows if r['dataset']==dataset and r['pseudocount']==pseudo]
            expected=rule['expected_pools']*len(plan['split_seeds'])*2
            donors=sorted({r['donor'] for r in cohort})
            for method in plan['methods']:
                selected=[r for r in cohort if r['method']==method];valid=[r for r in selected if r['validation_CLR_MSE'] is not None]
                effects=[]
                for donor in donors:
                    subset=[r for r in valid if r['donor']==donor];differences={}
                    for control in plan['controls']:
                        pairs=[(r,lookup[(dataset,r['case_id'],pseudo,r['split_seed'],r['direction'],control)]) for r in subset]
                        differences[control]=float(np.mean([a['validation_CLR_MSE']-b['validation_CLR_MSE'] for a,b in pairs])) if pairs and all(b['validation_CLR_MSE'] is not None for a,b in pairs) else None
                    effects.append({'donor':donor,'valid_records':len(subset),'mean_validation_CLR_MSE':float(np.mean([r['validation_CLR_MSE'] for r in subset])) if subset else None,
                        'loss_differences_vs_controls':differences})
                metric={'dataset':dataset,'pseudocount':pseudo,'method':method,'expected_records':expected,'actual_records':len(selected),'valid_records':len(valid),
                    'eligible_records':sum(r['eligible_equal_rank'] for r in selected),'mean_validation_CLR_MSE':float(np.mean([r['validation_CLR_MSE'] for r in valid])) if valid else None,
                    'mean_fit_CLR_MSE':float(np.mean([r['fit_CLR_MSE'] for r in valid])) if valid else None,'donors':effects}
                metrics.append(metric)
                if method==plan['primary_method']:
                    wins={control:sum(r['loss_differences_vs_controls'][control] is not None and r['loss_differences_vs_controls'][control]<0 for r in effects) for control in plan['controls']}
                    gates.append({'dataset':dataset,'pseudocount':pseudo,'donors_improved_vs_controls':wins,
                        'passes_capacity_gate':bool(len(valid)==expected and metric['eligible_records']==expected and len(donors)==rule['expected_donors'] and all(v>=rule['required_improved_donors'] for v in wins.values()))})
    return {'metrics':metrics,'capacity_gates':gates,'all_capacity_gates_pass':all(r['passes_capacity_gate'] for r in gates)}
