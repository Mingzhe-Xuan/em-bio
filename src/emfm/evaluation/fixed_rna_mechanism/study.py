"""Complete mechanism grids and donor-balanced summaries, retaining failures."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable
from emfm.evaluation.paired_analysis.study import write_json,write_rows
from .generation import make_queries,seed_for
from .inference import infer_query


def run_case(case,context,control,stimulated,truth,strata,settings,model_plan,providers,output,*,input_audit,query_builder=make_queries):
    output=Path(output);began=perf_counter()
    queries,arrays=query_builder(context.reference,context.partitions['count'],control,stimulated,truth,
                               int(control.sum()),strata,settings,case['case_id'])
    expected=len(settings['scenarios'])*len(settings['strengths'])*len(settings['noise_seeds'])
    if len(queries)!=expected:raise ValueError('Complete predeclared per-donor generator grid required')
    np.savez_compressed(output/'generation-arrays.npz',**arrays)
    np.savez_compressed(output/'query-counts.npz',counts=np.stack([
        q['counts'] if q.get('counts') is not None else np.zeros(len(control),np.int64) for q in queries]),
        generator_qualified=np.array([q['generator_qualified'] for q in queries]))
    write_json(output/'generation.json',[{k:v for k,v in q.items() if k!='counts'} for q in queries])
    write_json(output/'input-audit.json',input_audit)
    cache={};rows=[];new_calls=0
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace:
        for i,query in enumerate(queries):
            fits={};key=query.get('counts_sha256');cached=key in cache if key else False
            if query['generator_qualified']:
                if not cached:
                    fits=infer_query(query['counts'],context,model_plan,providers,
                                     seed=seed_for(settings['seed'],case['case_id'],key,'inference')%(2**32))
                    if set(fits)!=set(settings['methods']):raise ValueError('All predeclared methods must be attempted')
                    cache[key]=fits;new_calls+=len(fits)
                    trace.write(json.dumps({'query_counts_sha256':key,'query_index':i,'fits':fits},
                                           default=serializable,allow_nan=False)+'\n');trace.flush()
                fits=cache[key]
            for method in settings['methods']:
                record=fits.get(method,{'fit':{'converged':False,'status':'generator_ineligible'},'wall_seconds':0.})
                fit=record['fit'];qualified=bool(query['generator_qualified'] and fit['converged'] and fit.get('weights') is not None)
                prediction=np.asarray(fit['weights']) if fit.get('weights') is not None else None
                row={'dataset':'kang','donor':case['donor'],'original_case':case['case_id'],
                     'scenario':query['scenario'],'strength':query['strength'],'noise_seed':query['noise_seed'],
                     'method':method,'generator_qualified':bool(query['generator_qualified']),
                     'generator_status':query.get('status',query.get('generator_status')),
                     'qualified':qualified,'status':fit['status'],'counts_sha256':key,'fit_reused':cached,
                     'MSE':float(np.mean((prediction-query['truth'])**2)) if qualified else None,
                     'prediction':prediction.tolist() if prediction is not None else None,
                     'truth':query['truth'],'actual_type_counts':query['actual_type_counts'],
                     'expression_KL':query.get('expression_KL'),'matched_scale':query.get('matched_scale'),
                     'seconds_new_fit':record['wall_seconds'] if not cached else 0.,
                     'query_truth_used_for_inference':False}
                rows.append(row)
            write_json(output/'progress.json',{'completed_queries':i+1,'expected_queries':expected,
                       'unique_query_fits':len(cache),'method_calls':new_calls})
            if (i+1)%10==0:print(json.dumps({'mechanism_donor':case['donor'],'queries':i+1,'unique':len(cache)}),flush=True)
    write_json(output/'query-results.json',rows)
    failed=[{k:r[k] for k in ['donor','scenario','strength','noise_seed','method','status','generator_qualified','generator_status']}
            for r in rows if not r['qualified']]
    write_json(output/'failure_summary.json',failed)
    summary={'dataset':'kang','donor':case['donor'],'queries':len(queries),'method_rows':len(rows),
             'unique_queries_fit':len(cache),'new_method_calls':new_calls,'failed_method_rows':len(failed),
             'actual_type_counts_fixed_across_all_scenarios_and_strengths':True,
             'independent_biological_replicates':1,'query_truth_used_for_inference':False,
             'original_benchmark_modified':False,'new_main_table_scores':False,
             'seconds':perf_counter()-began}
    write_json(output/'summary.json',summary)
    return summary


def summarize_donors(directories,settings,output):
    output=Path(output);rows=[];donors=[]
    for directory in directories:
        summary=json.loads((Path(directory)/'summary.json').read_text())
        donors.append(summary['donor']);rows.extend(json.loads((Path(directory)/'query-results.json').read_text()))
    if len(donors)!=len(set(donors)) or sorted(donors)!=sorted(settings['donors']):
        raise ValueError('Every original unique held-out donor required; no pilot-only main summary')
    expected=len(settings['donors'])*len(settings['scenarios'])*len(settings['strengths'])*len(settings['noise_seeds'])*len(settings['methods'])
    keys=[tuple(r[k] for k in ['donor','scenario','strength','noise_seed','method']) for r in rows]
    expected_keys={(d,s,a,n,m) for d in settings['donors'] for s in settings['scenarios']
                   for a in settings['strengths'] for n in settings['noise_seeds'] for m in settings['methods']}
    if len(rows)!=expected or set(keys)!=expected_keys:
        raise ValueError('Complete original donor/seed/strength/scenario/method grid including failures required')
    curves=[];units=[]
    for scenario in settings['scenarios']:
        for delta in settings['strengths']:
            for method in settings['methods']:
                chosen=[r for r in rows if r['scenario']==scenario and r['strength']==delta and r['method']==method]
                anchor=[r for r in rows if r['scenario']==scenario and r['strength']==0 and r['method']==method]
                valid=all(r['qualified'] for r in chosen);values=[];anchor_values=[]
                for donor in settings['donors']:
                    by_donor=[r for r in chosen if r['donor']==donor]
                    if len(by_donor)!=len(settings['noise_seeds']):raise ValueError('All prespecified noise seeds required')
                    good=all(r['qualified'] for r in by_donor)
                    mse=float(np.mean([r['MSE'] for r in by_donor])) if good else None
                    donor_anchor=[r for r in anchor if r['donor']==donor]
                    anchor_good=all(r['qualified'] for r in donor_anchor)
                    anchor_mse=float(np.mean([r['MSE'] for r in donor_anchor])) if anchor_good else None
                    if anchor_good:anchor_values.append(anchor_mse)
                    if good:values.append(mse)
                    units.append({'donor':donor,'scenario':scenario,'strength':delta,'method':method,
                                  'queries':len(by_donor),'qualified_queries':sum(r['qualified'] for r in by_donor),
                                  'MSE':mse,'RMSE':float(np.sqrt(mse)) if good else None,
                                  'MSE_increment_over_zero':mse-anchor_mse if good and anchor_good else None})
                complete_pair=valid and len(anchor_values)==len(settings['donors'])
                curves.append({'scenario':scenario,'strength':delta,'method':method,
                    'donors':len(settings['donors']),'noise_queries':len(chosen),
                    'qualified_queries':sum(r['qualified'] for r in chosen),
                    'RMSE':float(np.sqrt(np.mean(values))) if valid else None,
                    'MSE_increment_over_zero':float(np.mean(values)-np.mean(anchor_values)) if complete_pair else None,
                    'RMSE_increment_over_zero':float(np.sqrt(np.mean(values))-np.sqrt(np.mean(anchor_values))) if complete_pair else None,
                    'successful_only_score_produced':False})
    write_json(output/'curves.json',curves);write_rows(output/'donor-curves.tsv',units)
    summary={'independent_donors':len(donors),'method_rows':len(rows),'curve_points':len(curves),
             'complete_curve_points':sum(r['RMSE'] is not None for r in curves),
             'all_failures_retained':True,'noise_seeds_are_not_biological_replicates':True,
             'nominal_confidence_intervals':False,'new_benchmark_or_main_table_selection':False}
    write_json(output/'summary.json',summary)
    return summary
