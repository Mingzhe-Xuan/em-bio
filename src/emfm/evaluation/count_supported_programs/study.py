"""Same twenty biological queries, only the source gene partition changes."""
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.evaluation.coherent_reference_cone.study import aggregate
from .inputs import biological_source_halves,source_reference
from .validation import validate_source_halves,validation_summary
from .fitting import prepare_count_programs,fit_case,save_fit_arrays
from emfm.evaluation.source_unit_programs import biological_evidence


def run_count_program_study(cases,plan,output,*,parent_profile_fits,parent_coherent_fits,parent_program_fits):
    output=Path(output);began=perf_counter();rows=[];arrays={};audits=[];validations=[];replays=[];calls=0
    if len(cases)!=plan['expected_pools'] or len({(c['dataset'],c['case_id']) for c in cases})!=len(cases):
        raise ValueError('Every original unique biological query required')
    for dataset,rule in plan['datasets'].items():
        chosen=[c for c in cases if c['dataset']==dataset]
        if len(chosen)!=rule['expected_pools'] or len({c['donor'] for c in chosen})!=rule['expected_donors']:
            raise ValueError('Original biological donor units required')
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace,gzip.open(output/'source-validation.jsonl.gz','xt',encoding='utf-8') as validation_file,(output/'predictions.jsonl').open('x') as pred:
        for i,case in enumerate(cases):
            identity={k:case[k] for k in ['dataset','case_id','donor','condition','types']};r=case['reference'];name='case'+str(i)
            source=[np.asarray(case['training_counts'])[:,:,k].T for k in range(len(case['types']))]
            smoothing=[plan['biological_reference_pseudocount'][case['dataset']]]*len(source)
            replay,_=source_reference(source,smoothing)
            replays.append(np.allclose(replay,r,atol=1e-14,rtol=0))
            before=perf_counter()
            halves,split_audit=biological_source_halves(case,seed=plan['seed'])
            half_evidence={side:biological_evidence(case,plan,side=side) for side in ('A','B')} if plan.get('source_evidence_policy') else None
            validation=validate_source_halves(halves,split_audit,plan,case['dataset']+'|'+case['case_id'],smoothing=smoothing,
                        evidence_weights_by_half=None if half_evidence is None else {s:v[0] for s,v in half_evidence.items()})
            if half_evidence is not None:validation['source_evidence_by_training_half']={s:v[1] for s,v in half_evidence.items()}
            validation_seconds=perf_counter()-before;validations.append({'dataset':case['dataset'],**validation})
            validation_file.write(json.dumps({**identity,'validation':validation,'seconds':validation_seconds},default=serializable,allow_nan=False)+'\n');validation_file.flush()
            before=perf_counter();weights,evidence_audit=biological_evidence(case,plan)
            parts,audit,count_fit=prepare_count_programs(r,source,plan,case['dataset']+'|'+case['case_id'],evidence_weights=weights);prep=perf_counter()-before
            audit['source_evidence']=evidence_audit
            save_fit_arrays(arrays,name,r,parts,count_fit);np.savez_compressed(output/'program-references.npz',**arrays)
            audits.append({**identity,'source_only':True,'preparation_seconds':prep,'independent_validation_seconds':validation_seconds,'programs':audit})
            write_json(output/'program-audits.json',audits)
            available={m:parent_profile_fits[case['dataset'],case['case_id'],m] for m in plan['profile_controls']}
            available.update({m:parent_coherent_fits[case['dataset'],case['case_id'],m] for m in plan['coherent_controls']})
            available.update({m:parent_program_fits[case['dataset'],case['case_id'],m] for m in plan['program_controls']})
            raw=available['raw_free']['fit'];replays.append(np.allclose(raw['weights'],case['parent_free_fit']['weights'],atol=plan['parent_fraction_replay_tolerance'],rtol=0))
            for method in plan['new_methods']:
                before=perf_counter()
                try:fit=fit_case(case['observed'],r,method,parts,plan,raw_joint=raw['joint_weights'])
                except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:fit={'converged':False,'status':'fit_exception','error':type(exc).__name__+': '+str(exc)}
                elapsed=perf_counter()-before;calls+=1;available[method]={'fit':fit,'attempt_wall_seconds':elapsed+prep}
                trace.write(json.dumps({**identity,'method':method,'fit':fit,'attempt_wall_seconds':elapsed,'source_preparation_seconds':prep},default=serializable,allow_nan=False)+'\n');trace.flush()
            for method in plan['methods']:
                record=available[method];fit=record['fit'];prediction=fit.get('weights')
                row={**identity,'method':method,'prediction':prediction,'UMI_source_truth':case['truth'],'MSE':float(np.mean((np.asarray(prediction)-case['truth'])**2)) if prediction is not None else None,
                     'converged':bool(fit['converged']),'status':fit['status'],'attempt_wall_seconds':record['attempt_wall_seconds'],'query_truth_used_for_inference':False}
                rows.append(row);pred.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');pred.flush()
            write_json(output/'progress.json',{'completed_cases':i+1,'new_fit_calls':calls});print(json.dumps({'count_program_case_complete':case['case_id'],'new_fit_calls':calls}),flush=True)
    summary={'metrics':[v for d in plan['datasets'] for v in aggregate(rows,plan['methods'],d)],'new_fit_calls':calls,'prediction_rows':len(rows),
             'source_program_preparation_seconds':sum(a['preparation_seconds'] for a in audits),
             'independent_source_validation_seconds':sum(a['independent_validation_seconds'] for a in audits),
             'source_validation':{d:validation_summary([v for v in validations if v['dataset']==d]) for d in plan['datasets']},
             'all_original_references_and_controls_replayed':all(replays),'seconds':perf_counter()-began,
             'all_original_cases_retained':True,'no_new_benchmark':True,'novel_algorithm_claim':False}
    write_json(output/'summary.json',summary);write_json(output/'cases.json',[{k:c[k] for k in ['dataset','case_id','donor','condition','types','truth','genes']} for c in cases])
    if not all(replays):raise RuntimeError('Original source/reference/control replay failed; every attempt retained')
    return summary
