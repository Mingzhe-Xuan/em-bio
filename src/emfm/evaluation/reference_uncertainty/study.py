"""Whole-cohort deletion with raw references and original budgets refitted."""
from dataclasses import replace
import gzip,json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.donor_bootstrap.inputs import bootstrap_reference
from emfm.evaluation.donor_bootstrap.study import case_grid,replay,score_cases
from emfm.evaluation.paired_analysis.study import write_json,write_rows
from emfm.evaluation.program_screen.evaluate import serializable


def drop_donor(cases,donors,omitted,minimum_training_donors=2):
    donors=tuple(donors)
    if (omitted not in donors or len(set(donors))!=len(donors)
            or type(minimum_training_donors) is not int or minimum_training_donors<1):
        raise ValueError('One actual cohort identity and fixed distinct-source support required')
    conditions=case_grid(cases,{'donors':donors,'conditions_per_donor':len({c['inference'].condition for c in cases})})
    remaining=tuple(d for d in donors if d!=omitted)
    if len(remaining)-1<minimum_training_donors:
        raise ValueError('Deletion cannot supply the minimum distinct real training donors')
    result=[]
    for case in cases:
        context=case['inference']
        bootstrap_reference(context,donors,{d:1 for d in donors},minimum_training_donors=minimum_training_donors)
        if context.query_donor==omitted:continue
        keep=[i for i,d in enumerate(context.source_donors) if d!=omitted]
        sources=tuple(np.asarray(x)[:,keep].copy() for x in context.source_by_type)
        for value in sources:value.setflags(write=False)
        reduced=replace(context,source_donors=tuple(context.source_donors[i] for i in keep),source_by_type=sources)
        bootstrap_reference(reduced,remaining,{d:1 for d in remaining},minimum_training_donors=minimum_training_donors)
        result.append({**case,'inference':reduced})
    if len(result)!=len(remaining)*len(conditions):raise AssertionError('Every retained donor and condition required')
    return result,remaining


def paired_effect(score,methods):
    a,b=[score['RMSE'][m] for m in methods]
    return {'delta_RMSE':a-b if score['complete'] else None,
            'delta_MSE':a*a-b*b if score['complete'] else None}


def complete_range(values,expected):
    if len(values)!=expected or any(x is None or not np.isfinite(x) for x in values):return None
    return [min(values),max(values)]


def run(cases,settings,dataset,output,fit):
    output=Path(output);began=perf_counter();rule=settings['datasets'][dataset]
    donors=tuple(rule['donors']);methods=settings['methods'];case_grid(cases,rule)
    if len(methods)!=2 or len(set(methods))!=2:raise ValueError('Exactly the two original paired methods required')
    design=[]
    for omitted in donors:
        reduced,remaining=drop_donor(cases,donors,omitted,settings['minimum_training_donors'])
        design.append((omitted,reduced,remaining))
    write_json(output/'design.json',[{'omitted':d,'remaining_donors':rest,'query_conditions':len(c)} for d,c,rest in design])
    rows=[];queries=[];drift=[]
    with gzip.open(output/'query-refit-traces.jsonl.gz','xt',encoding='utf-8') as trace:
        def full_fit(context,multiplicity):return fit(context,donors,multiplicity)
        originals,anchor=replay(cases,rule,settings,full_fit,trace)
        for method,expected in settings['replay_RMSE'][dataset].items():
            value=anchor['RMSE'][method]
            if value is None or abs(value-expected)>settings['replay_tolerance']:anchor['complete']=False
        write_json(output/'all-ones-replay.json',anchor)
        if not anchor['complete']:raise ValueError('Original all-ones reference/program/prediction/macro replay failed')
        _,anchor_details=score_cases(cases,originals,donors,{d:1 for d in donors},methods)
        for omitted,reduced,remaining in design:
            records={};multiplicity={d:1 for d in remaining}
            for case in reduced:
                context=case['inference'];record=fit(context,remaining,multiplicity);records[context.case_id]=record
                trace.write(json.dumps({'kind':'whole_cohort_delete_one_refit','omitted':omitted,
                    'remaining_donors':remaining,'case_id':context.case_id,'fit':record},default=serializable,allow_nan=False)+'\n');trace.flush()
                for method in methods:
                    value=record['methods'][method];old=originals[context.case_id]['methods'][method]
                    change=None
                    if value['qualified']:
                        q=np.asarray(value['prediction'],float);base=np.asarray(old['prediction'],float)
                        if (q.shape!=base.shape or not np.isfinite(q).all() or np.any(q<0) or abs(q.sum()-1)>1e-6):
                            raise ValueError('Full qualified type simplex required before drift analysis')
                        change=float(np.sum(np.abs(q-base)))
                    drift.append({'omitted':omitted,'case_id':context.case_id,'donor':context.query_donor,
                        'condition':context.condition,'method':method,'qualified':bool(value['qualified']),
                        'prediction_L1_change':change,'status':value['status']})
            score,details=score_cases(reduced,records,remaining,multiplicity,methods)
            rows.append({'omitted':omitted,'remaining_donors':remaining,'query_conditions':len(reduced),
                **score,**paired_effect(score,methods),'reference_program_and_signature_refitted':True})
            queries.extend([{'omitted':omitted,**r} for r in details])
            write_json(output/'progress.json',{'completed_deletions':len(rows),'planned_deletions':len(donors),
                'complete_deletions':sum(r['complete'] for r in rows)})
            print(json.dumps({'dataset':dataset,'omitted':omitted,'complete':score['complete']}),flush=True)
    write_json(output/'deletion-results.json',rows);write_rows(output/'query-scores.tsv',queries)
    write_rows(output/'prediction-drift.tsv',drift);write_rows(output/'anchor-query-scores.tsv',anchor_details)
    effect_range=complete_range([r['delta_MSE'] for r in rows],len(donors))
    summary={'dataset':dataset,'original_donors':len(donors),'planned_deletions':len(donors),
        'recorded_deletions':len(rows),'complete_deletions':sum(r['complete'] for r in rows),
        'original_RMSE':anchor['RMSE'],'original_delta_MSE':anchor['RMSE'][methods[0]]**2-anchor['RMSE'][methods[1]]**2,
        'complete_deletion_delta_MSE_range':effect_range,
        'complete_deletion_delta_RMSE_range':complete_range([r['delta_RMSE'] for r in rows],len(donors)),
        'every_deletion_favors_primary':bool(effect_range[1]<0) if effect_range else None,
        'new_original_query_refits':len(cases),'new_deletion_query_refits':sum(len(c) for _,c,_ in design),
        'method_prediction_L1_range':{m:complete_range([r['prediction_L1_change'] for r in drift if r['method']==m],
            sum(len(c) for _,c,_ in design)) for m in methods},
        'whole_original_identity_deleted_from_queries_and_references':True,
        'all_donor_conditions_paired':True,'all_remaining_queries_refitted':True,'fixed_original_panels':True,
        'nominal_population_confidence_interval':False,'independent_deletion_replicates_claimed':False,
        'successful_subset_range_produced':False,'seconds':perf_counter()-began}
    write_json(output/'summary.json',summary);return summary
