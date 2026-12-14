"""Average stochastic losses before paired biological-unit sensitivity analysis."""
import numpy as np
from emfm.evaluation.paired_analysis.stats import sample_errors,pair_summary


def paired_seed_losses(canonical,primary,predictions,*,seed=20261208,repeats=2000):
    if not predictions or any(set(p)!=set(canonical) for p in predictions):
        raise ValueError('Every seed must retain every original fold, including failures')
    rows=[]
    for dataset in ['kang','baron','cellbench','gse220605']:
        keys=sorted(k for k in canonical if k[0]==dataset)
        failed=[k[1] for k in keys if not primary[k]['qualified'] or any(p[k] is None for p in predictions)]
        if failed:
            rows.append({'dataset':dataset,'complete':False,'failed_folds':failed,'seed_count':len(predictions)});continue
        ea=[];eb=[];w=[];clusters=[]
        for key in keys:
            f=canonical[key];ea.extend(sample_errors(primary[key]['prediction'],f['truth']))
            eb.extend(np.mean([sample_errors(p[key],f['truth']) for p in predictions],axis=0))
            w.extend(f['weights']);clusters.extend(f['clusters'])
        rows.append({'dataset':dataset,'complete':True,'seed_count':len(predictions),
            'stochastic_losses_averaged_not_predictions':True,
            **pair_summary(ea,eb,w,clusters,repeats=repeats,seed=seed)})
    return rows


def reference_effects(anchors,deletions,seed_rows,donors,method):
    from emfm.evaluation.reference_uncertainty.collection import fixed_query_reference_omissions
    from emfm.evaluation.reference_uncertainty.study import complete_range
    if not seed_rows:raise ValueError('Declared complete seed list required')
    expected={(r['case_id'],None) for r in anchors}|{(r['case_id'],r['omitted']) for r in deletions}
    seeds=[]
    for rows in seed_rows:
        mapping={(r['fold'],r['omitted']):r for r in rows}
        if len(mapping)!=len(rows) or set(mapping)!=expected:raise ValueError('Every seed needs exact original reference contexts')
        seeds.append(mapping)
    added_anchor=[];added_deletion=[]
    for source,dest in [(anchors,added_anchor),(deletions,added_deletion)]:
        for old in source:
            key=old['case_id'],old.get('omitted');values=[s[key] for s in seeds]
            valid=all(v['budget_valid'] and not v.get('error') for v in values)
            dest.append({**old,'method':method,'qualified':valid,'MSE':float(np.mean([v['MSE'] for v in values])) if valid else None})
    methods=['shared_count4',method]
    fixed=fixed_query_reference_omissions(anchors+added_anchor,deletions+added_deletion,donors,methods)
    cohort=[]
    for omitted in donors:
        rows=[r for r in deletions+added_deletion if r['omitted']==omitted]
        scores={}
        for name in methods:
            values=[float(r['MSE']) if r['qualified'] is True or r['qualified']=='True' else None for r in rows if r['method']==name]
            scores[name]=float(np.mean(values)) if values and all(v is not None for v in values) else None
        complete=all(v is not None for v in scores.values())
        cohort.append({'omitted':omitted,'complete':complete,'method_MSE':scores,
            'delta_RMSE':float(np.sqrt(scores[methods[0]])-np.sqrt(scores[method])) if complete else None})
    return {'fixed_original_queries':fixed,'whole_cohort_deletion':cohort,
        'fixed_query_delta_RMSE_range':complete_range([r['delta_RMSE'] for r in fixed],len(donors)),
        'whole_cohort_delta_RMSE_range':complete_range([r['delta_RMSE'] for r in cohort],len(donors)),
        'seeds_are_not_biological_replicates':True,'population_CI':False}
