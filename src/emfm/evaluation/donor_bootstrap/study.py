"""All-ones replay, whole-donor reference refits, and complete pilot records."""
import gzip,json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable
from emfm.evaluation.paired_analysis.study import write_json
from .design import checked_multiplicity,cohort_seed,design_rows,exact_support_counts,canonical_partition


def case_grid(cases,rule):
    identities=[(c['inference'].query_donor,c['inference'].condition) for c in cases]
    conditions=tuple(sorted({t for _,t in identities}))
    if (len(identities)!=len(set(identities)) or len(conditions)!=rule['conditions_per_donor']
            or set(identities)!={(d,t) for d in rule['donors'] for t in conditions}
            or len({c['inference'].case_id for c in cases})!=len(cases)):
        raise ValueError('Every original unique donor/condition case required')
    return conditions


def score_cases(cases,records,donors,multiplicity,methods):
    checked_multiplicity(donors,multiplicity)
    conditions=case_grid(cases,{'donors':donors,'conditions_per_donor':len({c['inference'].condition for c in cases})})
    expected={c['inference'].case_id for c in cases if multiplicity[c['inference'].query_donor]>0}
    if set(records)!=expected:raise ValueError('Exactly all present original donor/condition fits required')
    totals={m:0. for m in methods};valid={m:True for m in methods};rows=[]
    for case in cases:
        context=case['inference'];copies=multiplicity[context.query_donor]
        if not copies:continue
        truth=np.asarray(case['truth'],float)
        if truth.shape!=(len(context.types),) or not np.isfinite(truth).all() or np.any(truth<0) or abs(truth.sum()-1)>1e-12:
            raise ValueError('Complete unchanged original scoring truth required')
        fit=records[context.case_id]
        if set(fit['methods'])!=set(methods):raise ValueError('Both original methods, including failures, required')
        weight=copies/(len(donors)*len(conditions))
        for method in methods:
            record=fit['methods'][method];prediction=record.get('prediction');mse=None
            if record['qualified']:
                q=np.asarray(prediction,float)
                if q.shape!=truth.shape or not np.isfinite(q).all() or np.any(q<0) or abs(q.sum()-1)>1e-6:
                    raise ValueError('Qualified bootstrap predictions must retain the full original simplex')
                mse=float(np.mean((q-truth)**2));totals[method]+=weight*mse
            else:valid[method]=False
            rows.append({'donor':context.query_donor,'condition':context.condition,'case_id':context.case_id,'method':method,
                'empirical_copies':copies,'weight':weight,'qualified':bool(record['qualified']),'MSE':mse,'status':record['status'],
                'error':record.get('error'),'prediction':prediction,'truth':truth.tolist()})
    return {'method_complete':valid,'RMSE':{m:float(np.sqrt(totals[m])) if valid[m] else None for m in methods},
            'complete':all(valid.values()),'successful_only_score_produced':False},rows


def replay(cases,rule,settings,fit,trace):
    methods=settings['methods'];values={d:1 for d in rule['donors']};records={};audit=[]
    for case in cases:
        context=case['inference'];record=fit(context,values);records[context.case_id]=record
        trace.write(json.dumps({'kind':'all_ones_refit','multiplicity':values,'case_id':context.case_id,'fit':record},default=serializable,allow_nan=False)+'\n');trace.flush()
        labels=record.get('count_labels')
        same=labels is not None and canonical_partition(labels)==canonical_partition(case['original_labels'])
        errors={}
        for method in methods:
            r=record['methods'][method]
            errors[method]=float(np.max(np.abs(np.asarray(r['prediction'])-case['original_predictions'][method]))) if r['qualified'] and r.get('prediction') is not None else None
        audit.append({'case_id':context.case_id,'donor':context.query_donor,'condition':context.condition,
            'original_hard_partition_replayed_up_to_label_naming':same,'prediction_max_absolute_errors':errors,
            'qualified':same and all(e is not None and e<=settings['replay_tolerance'] for e in errors.values())})
    result,_=score_cases(cases,records,rule['donors'],values,methods)
    complete=all(a['qualified'] for a in audit) and result['complete']
    return records,{'cases':audit,'RMSE':result['RMSE'],'complete':complete,'new_original_fit_calls':len(records)}


def run_chunk(cases,settings,dataset,output,fit,*,start=0,stop=None,replay_only=False):
    output=Path(output);began=perf_counter();rule=settings['datasets'][dataset];case_grid(cases,rule)
    stop=settings['pilot_repeats'] if stop is None else stop
    if not 0<=start<stop<=settings['pilot_repeats']:raise ValueError('Explicit original pilot replicate interval required')
    design=design_rows(rule['donors'],settings['pilot_repeats'],cohort_seed(settings['seed'],dataset),settings['minimum_training_donors'])
    write_json(output/'global-design.json',design);write_json(output/'exact-support.json',exact_support_counts(len(rule['donors']),settings['minimum_training_donors']))
    results=[];queries=[];new_calls=0;reuse=0
    with gzip.open(output/'query-refit-traces.jsonl.gz','xt',encoding='utf-8') as trace:
        original,audit=replay(cases,rule,settings,fit,trace);write_json(output/'all-ones-replay.json',audit)
        for method,expected in settings['replay_RMSE'][dataset].items():
            value=audit['RMSE'][method]
            if value is None or abs(value-expected)>settings['replay_tolerance']:audit['complete']=False
        write_json(output/'all-ones-replay.json',audit)
        if not audit['complete']:raise ValueError('Original all-ones reference/program/primary/EMixed prediction or score replay failed; no pilot refits adopted')
        cache={tuple(1 for _ in rule['donors']):original}
        if not replay_only:
            for row in design[start:stop]:
                m=row['multiplicity'];key=checked_multiplicity(rule['donors'],m)
                record={k:row[k] for k in ['replicate','multiplicity','distinct_original_donors','design_qualified','status']}
                if not row['design_qualified']:
                    record.update(complete=False,method_complete={s:False for s in settings['methods']},
                        RMSE={s:None for s in settings['methods']},delta_RMSE=None,attempted_query_conditions=0,
                        successful_only_score_produced=False)
                else:
                    present=[c for c in cases if m[c['inference'].query_donor]>0]
                    cached=key in cache
                    if cached:records=cache[key];reuse+=len(records)
                    else:
                        records={}
                        for case in present:
                            context=case['inference'];fitted=fit(context,m);new_calls+=1;records[context.case_id]=fitted
                            trace.write(json.dumps({'kind':'empirical_donor_refit','replicate_first_seen':row['replicate'],
                                'multiplicity':m,'case_id':context.case_id,'fit':fitted},default=serializable,allow_nan=False)+'\n');trace.flush()
                        cache[key]=records
                    score,details=score_cases(cases,records,rule['donors'],m,settings['methods'])
                    queries.extend([{'replicate':row['replicate'],'fit_reused':cached,**q} for q in details])
                    a,b=[score['RMSE'][method] for method in settings['methods']]
                    record.update(**score,delta_RMSE=a-b if score['complete'] else None,
                                  attempted_query_conditions=len(records),fit_reused=cached)
                    if not score['complete']:record['status']='at_least_one_method_query_ineligible'
                results.append(record)
                write_json(output/'progress.json',{'completed_replicates':len(results),'start':start,'stop':stop,
                    'new_query_refits':new_calls,'reused_query_fits':reuse})
                if len(results)%10==0:print(json.dumps({'bootstrap_dataset':dataset,'replicates':len(results),'new_query_refits':new_calls}),flush=True)
    write_json(output/'replicate-results.json',results)
    with gzip.open(output/'query-scores.jsonl.gz','xt',encoding='utf-8') as stream:
        for row in queries:stream.write(json.dumps(row,allow_nan=False)+'\n')
    summary={'dataset':dataset,'phase':'replay' if replay_only else 'pilot_chunk','start':start,'stop':stop,
        'requested_replicates':0 if replay_only else stop-start,'recorded_replicates':len(results),
        'design_supported_replicates':sum(r['design_qualified'] for r in results),'complete_replicates':sum(r['complete'] for r in results),
        'original_all_ones_replay_passed':True,'new_original_query_refits':len(original),'new_bootstrap_query_refits':new_calls,
        'reused_query_fits':reuse,'independent_original_donors':len(rule['donors']),
        'all_donor_conditions_paired':True,'whole_query_original_identity_excluded':True,'reference_and_programs_refitted':True,
        'author_EMixed_signature_and_inference_refitted':True,'fixed_original_panels':True,
        'successful_subset_quantiles_produced':False,'nominal_confidence_intervals':False,'seconds':perf_counter()-began}
    write_json(output/'summary.json',summary);return summary


def summarize_chunks(directories,settings,dataset,output):
    rows=[];intervals=[]
    design=design_rows(settings['datasets'][dataset]['donors'],settings['pilot_repeats'],cohort_seed(settings['seed'],dataset),settings['minimum_training_donors'])
    for path in directories:
        path=Path(path);s=json.loads((path/'summary.json').read_text())
        if s['phase']!='pilot_chunk' or s['dataset']!=dataset or not s['original_all_ones_replay_passed']:
            raise ValueError('Successful original-replayed pilot chunks required')
        if json.loads((path/'global-design.json').read_text())!=design:
            raise ValueError('Every chunk must retain the same complete global donor design')
        data=json.loads((path/'replicate-results.json').read_text())
        if len(data)!=s['stop']-s['start'] or [r['replicate'] for r in data]!=list(range(s['start'],s['stop'])):
            raise ValueError('Every declared original pilot interval row, including failures, required')
        rows.extend(data);intervals.append([s['start'],s['stop']])
    rows.sort(key=lambda r:r['replicate'])
    if [r['replicate'] for r in rows]!=list(range(settings['pilot_repeats'])):raise ValueError('Exactly all predeclared pilot replicates required; no overlap or successful-only subset')
    for row,expected in zip(rows,design):
        if row['multiplicity']!=expected['multiplicity'] or row['design_qualified']!=expected['design_qualified']:
            raise ValueError('One shared original global identity mapping must match all chunks')
    complete=all(row['complete'] for row in rows)
    summary={'dataset':dataset,'pilot_replicates':len(rows),'complete_replicates':sum(r['complete'] for r in rows),
        'design_unsupported_replicates':sum(not r['design_qualified'] for r in rows),
        'supported_but_fit_incomplete_replicates':sum(r['design_qualified'] and not r['complete'] for r in rows),
        'pilot_delta_RMSE_quantiles_if_all_complete':np.quantile([r['delta_RMSE'] for r in rows],[.025,.5,.975]).tolist() if complete else None,
        'nominal_population_confidence_intervals':False,'successful_subset_quantiles_produced':False,
        'independent_original_donors':len(settings['datasets'][dataset]['donors']),'fixed_original_panels':True,
        'cohort_identity_copies_are_not_independent_donors':True,'chunk_intervals':intervals,
        'final_interval_analysis_requires_separate_support_and_budget_decision':True}
    write_json(Path(output)/'replicate-results.json',rows);write_json(Path(output)/'summary.json',summary);return summary
