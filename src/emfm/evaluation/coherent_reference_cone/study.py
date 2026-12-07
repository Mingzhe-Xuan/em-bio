"""Existing twenty biological queries; no held-out truth used for model choice."""
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.models.affine_reference_cone import AffineReferenceCone, fit_affine_cone
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.evaluation.program_screen.evaluate import serializable, write_json
from .fitting import fit_shared


def aggregate(rows, methods, dataset):
    result=[]
    for method in methods:
        selected=[r for r in rows if r['dataset']==dataset and r['method']==method]
        complete=bool(selected) and all(r['converged'] and r['MSE'] is not None for r in selected)
        result.append({'dataset':dataset,'method':method,'cases':len(selected),'certified_cases':sum(r['converged'] for r in selected),
            'RMSE_all_cases':float(np.sqrt(np.mean([r['MSE'] for r in selected]))) if complete else None,
            'RMSE_feasible_diagnostic':float(np.sqrt(np.mean([r['MSE'] for r in selected if r['MSE'] is not None]))) if any(r['MSE'] is not None for r in selected) else None,
            'attempt_seconds':sum(r['attempt_wall_seconds'] for r in selected)})
    return result


def run_coherent(cases, plan, output, *, parent_profile_fits):
    output=Path(output);started=perf_counter();rows=[];calls=0;arrays={};replays=[];nesting=[]
    keys={(c['dataset'],c['case_id']) for c in cases}
    if len(cases)!=plan['expected_pools'] or len(keys)!=len(cases) or set(parent_profile_fits)!={(d,c,m) for d,c in keys for m in plan['controls']}:raise ValueError('All original unique cases and frozen controls required')
    for dataset,rule in plan['datasets'].items():
        subset=[c for c in cases if c['dataset']==dataset]
        if len(subset)!=rule['expected_pools'] or len({c['donor'] for c in subset})!=rule['expected_donors']:raise ValueError('Original biological units required')
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace,(output/'predictions.jsonl').open('x') as pred:
        for i,case in enumerate(cases):
            identity={k:case[k] for k in ['dataset','case_id','donor','condition','types']};r=case['reference'];base=r.mean(axis=2)
            arrays['case'+str(i)+'_reference']=r;arrays['case'+str(i)+'_baseline']=base
            np.savez_compressed(output/'references.npz',**arrays)
            available={m:parent_profile_fits[case['dataset'],case['case_id'],m] for m in plan['controls']}
            raw=available['raw_free']['fit'];zero=TemplateGeneContext(case['observed'],r,np.empty((len(case['observed']),0)))
            value=zero.evaluate(np.asarray(raw['joint_weights']).reshape(-1),np.empty(0))
            replays.append(all(a['fit']['converged'] for a in available.values()) and abs(value['negative_log_score_per_read']-raw['negative_log_score_per_read'])<1e-10 and np.allclose(raw['weights'],case['parent_free_fit']['weights'],atol=plan['parent_fraction_replay_tolerance'],rtol=0))
            for method in plan['new_methods']:
                before=perf_counter()
                try:
                    if method=='independent_affine':
                        fit=fit_affine_cone(AffineReferenceCone(case['observed'],r,**plan['model_settings']),initial_joint_weights=np.asarray(raw['joint_weights']),certificate_norm_bound='sharp',**plan['cone_fit_settings'])
                    else:fit=fit_shared(case['observed'],base,r,method,plan,case['dataset']+'|'+case['case_id'])
                except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:fit={'converged':False,'status':'fit_exception','error':type(exc).__name__+': '+str(exc)}
                elapsed=perf_counter()-before;calls+=1;available[method]={'fit':fit,'attempt_wall_seconds':elapsed}
                trace.write(json.dumps({**identity,'method':method,'fit':fit,'attempt_wall_seconds':elapsed},default=serializable,allow_nan=False)+'\n');trace.flush()
                print(json.dumps({'case':case['case_id'],'method':method,'status':fit['status'],'seconds':elapsed}),flush=True)
            lower=available['independent_affine']['fit']
            for method in plan['methods']:
                record=available[method];fit=record['fit'];prediction=fit.get('weights');mse=float(np.mean((np.asarray(prediction)-case['truth'])**2)) if prediction is not None else None
                if method in plan['shared_methods'] and lower.get('converged') and 'negative_log_score_per_read' in fit:
                    nesting.append(lower['negative_log_score_per_read']<=fit['negative_log_score_per_read']+2e-6)
                row={**identity,'method':method,'prediction':prediction,'UMI_source_truth':case['truth'],'MSE':mse,'converged':bool(fit['converged']),'status':fit['status'],
                    'attempt_wall_seconds':record['attempt_wall_seconds'],'query_truth_used_for_inference':False}
                rows.append(row);pred.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');pred.flush()
            write_json(output/'progress.json',{'completed_cases':i+1,'new_fits':calls})
    metrics=[v for dataset in plan['datasets'] for v in aggregate(rows,plan['methods'],dataset)]
    summary={'metrics':metrics,'new_fit_calls':calls,'prediction_rows':len(rows),'all_original_control_replays':all(replays),
        'independent_relaxation_checks':len(nesting),'all_independent_relaxation_checks':all(nesting),'seconds':perf_counter()-started,
        'all_original_cases_retained':True,'no_new_benchmark':True,'legacy_donor_gates_descriptive_only':True,'new_methods_joint_global_certificate':False,'novel_algorithm_claim':False}
    write_json(output/'cases.json',[{k:c[k] for k in ['dataset','case_id','donor','condition','types','truth','genes']} for c in cases]);write_json(output/'summary.json',summary)
    if not all(replays) or not all(nesting):raise RuntimeError('Frozen control or independent relaxation replay failed; all attempts retained')
    return summary
