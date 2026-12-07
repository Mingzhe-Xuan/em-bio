"""Original twenty biological queries, exact old controls, no new data."""
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.coherent_reference_cone.study import aggregate
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.models.template_gene_context import TemplateGeneContext
from .fitting import prepare_programs,fit_program_case,compact_fit


def run_programwise_study(cases,plan,output,*,parent_profile_fits,parent_coherent_fits):
    output=Path(output);started=perf_counter();rows=[];calls=0;arrays={};audits=[];replays=[]
    keys={(c['dataset'],c['case_id']) for c in cases}
    if len(cases)!=plan['expected_pools'] or len(keys)!=len(cases):raise ValueError('Every original unique biological case required')
    if set(parent_profile_fits)!={(d,c,m) for d,c in keys for m in plan['profile_controls']}:raise ValueError('Every frozen profile control required')
    if set(parent_coherent_fits)!={(d,c,m) for d,c in keys for m in plan['coherent_controls']}:raise ValueError('Every frozen shared donor control required')
    for dataset,rule in plan['datasets'].items():
        chosen=[c for c in cases if c['dataset']==dataset]
        if len(chosen)!=rule['expected_pools'] or len({c['donor'] for c in chosen})!=rule['expected_donors']:raise ValueError('Original donor units required')
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace,(output/'predictions.jsonl').open('x') as predictions:
        for i,case in enumerate(cases):
            identity={k:case[k] for k in ['dataset','case_id','donor','condition','types']};r=case['reference'];before=perf_counter()
            parts,audit=prepare_programs(r,plan,case['dataset']+'|'+case['case_id']);preparation=perf_counter()-before
            arrays['case'+str(i)+'_reference']=r
            for name,g in parts.items():arrays['case'+str(i)+'_'+name]=g
            np.savez_compressed(output/'program-references.npz',**arrays);audits.append({**identity,'preparation_seconds':preparation,'source_only':True,'partitions':audit});write_json(output/'program-audits.json',audits)
            available={m:parent_profile_fits[case['dataset'],case['case_id'],m] for m in plan['profile_controls']}
            available.update({m:parent_coherent_fits[case['dataset'],case['case_id'],m] for m in plan['coherent_controls']})
            raw=available['raw_free']['fit'];model=TemplateGeneContext(case['observed'],r,np.empty((len(r),0)))
            check=model.evaluate(np.asarray(raw['joint_weights']).reshape(-1),np.empty(0))
            replays.append(all(a['fit']['converged'] for a in available.values()) and abs(check['negative_log_score_per_read']-raw['negative_log_score_per_read'])<1e-10 and np.allclose(raw['weights'],case['parent_free_fit']['weights'],atol=plan['parent_fraction_replay_tolerance'],rtol=0))
            for method in plan['new_methods']:
                before=perf_counter()
                try:fit=fit_program_case(case['observed'],r,method,parts,plan,raw_joint=raw['joint_weights'])
                except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:fit={'converged':False,'status':'fit_exception','error':type(exc).__name__+': '+str(exc)}
                fit=compact_fit(fit);elapsed=perf_counter()-before;calls+=1;available[method]={'fit':fit,'attempt_wall_seconds':elapsed+preparation}
                trace.write(json.dumps({**identity,'method':method,'fit':fit,'attempt_wall_seconds':elapsed},default=serializable,allow_nan=False)+'\n');trace.flush()
            for method in plan['methods']:
                record=available[method];fit=record['fit'];prediction=fit.get('weights');mse=float(np.mean((np.asarray(prediction)-case['truth'])**2)) if prediction is not None else None
                row={**identity,'method':method,'prediction':prediction,'UMI_source_truth':case['truth'],'MSE':mse,'converged':bool(fit['converged']),'status':fit['status'],
                    'attempt_wall_seconds':record['attempt_wall_seconds'],'query_truth_used_for_inference':False}
                rows.append(row);predictions.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');predictions.flush()
            print(json.dumps({'case_complete':case['case_id'],'new_method_calls':calls}),flush=True)
            write_json(output/'progress.json',{'completed_cases':i+1,'new_method_calls':calls})
    summary={'metrics':[v for d in plan['datasets'] for v in aggregate(rows,plan['methods'],d)],'new_fit_calls':calls,'prediction_rows':len(rows),
        'all_original_control_replays':all(replays),'seconds':perf_counter()-started,'all_original_cases_retained':True,'no_new_benchmark':True,
        'novel_algorithm_claim':False,'legacy_donor_gates_descriptive_only':True}
    write_json(output/'summary.json',summary);write_json(output/'cases.json',[{k:c[k] for k in ['dataset','case_id','donor','condition','types','truth','genes']} for c in cases])
    if not all(replays):raise RuntimeError('Original controls failed replay; all attempts retained')
    return summary
