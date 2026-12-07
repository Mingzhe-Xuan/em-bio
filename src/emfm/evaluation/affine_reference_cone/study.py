"""Same fixed biological queries; legacy donor gates remain descriptive."""
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.evaluation.program_profile.study import summarize
from emfm.models.affine_reference_cone import AffineReferenceCone,fit_affine_cone
from emfm.models.template_gene_context import TemplateGeneContext


def run_affine_cone(cases,plan,output,*,parent_profile_fits):
    output=Path(output);started=perf_counter();rows=[];fits=0;replays=[];nesting=[];new_seconds=0.;inherited_seconds=0.
    keys={(c['dataset'],c['case_id']) for c in cases};expected={(d,c,m) for d,c in keys for m in plan['controls']}
    if len(cases)!=plan['expected_pools'] or len(keys)!=len(cases) or set(parent_profile_fits)!=expected:raise ValueError('Complete unique original cases and all frozen outer controls required')
    if any((output/p).exists() for p in ['fit-traces.jsonl.gz','predictions.jsonl']):raise FileExistsError('Fresh cone output required')
    for dataset,rule in plan['datasets'].items():
        selected=[c for c in cases if c['dataset']==dataset]
        if len(selected)!=rule['expected_pools'] or len({c['donor'] for c in selected})!=rule['expected_donors']:raise ValueError('Original biological units required')
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace,(output/'predictions.jsonl').open('x') as predictions:
        for case in cases:
            identity={k:case[k] for k in ['dataset','case_id','donor','condition','types']};available={}
            for method in plan['controls']:
                parent=parent_profile_fits[case['dataset'],case['case_id'],method]
                if not parent['fit']['converged']:raise ValueError('Frozen controls must all be certified')
                available[method]=parent;inherited_seconds+=parent['attempt_wall_seconds']
            original=case['parent_free_fit'];raw=available['raw_free']['fit'];zero=TemplateGeneContext(case['observed'],case['reference'],np.empty((len(case['observed']),0)))
            check=zero.evaluate(np.asarray(raw['joint_weights']).reshape(-1),np.empty(0))
            replays.append(abs(check['negative_log_score_per_read']-raw['negative_log_score_per_read'])<=1e-10 and np.allclose(raw['weights'],original['weights'],rtol=0,atol=plan['parent_fraction_replay_tolerance']))
            before=perf_counter()
            try:
                prepared=AffineReferenceCone(case['observed'],case['reference'],**plan['model_settings'])
                fit=fit_affine_cone(prepared,initial_joint_weights=np.asarray(raw['joint_weights']),**plan['cone_fit_settings'])
            except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as exc:fit={'converged':False,'status':'cone_exception','error':type(exc).__name__+': '+str(exc)}
            elapsed=perf_counter()-before;new_seconds+=elapsed;fits+=1
            if fit.get('likelihood_certified'):
                passed=fit['negative_log_score_per_read']<=raw['negative_log_score_per_read']+1e-10;nesting.append(passed)
                if not passed:fit={**fit,'converged':False,'status':'nested_likelihood_replay_failed'}
            available[plan['primary_method']]={'fit':fit,'attempt_wall_seconds':elapsed+available['raw_free']['attempt_wall_seconds']}
            trace.write(json.dumps({**identity,'fit':fit,'attempt_wall_seconds':elapsed},default=serializable,allow_nan=False)+'\n');trace.flush()
            for method in plan['methods']:
                record=available[method];answer=record['fit'];prediction=answer.get('weights')
                mse=float(np.mean((np.asarray(prediction)-case['truth'])**2)) if prediction is not None else None
                row={**identity,'method':method,'prediction':prediction,'UMI_source_truth':case['truth'],'MSE':mse,'converged':bool(answer['converged']),
                    'status':answer['status'],'attempt_wall_seconds':record['attempt_wall_seconds'],'query_truth_used_for_inference':False,
                    'global_likelihood_gap':answer.get('global_objective_error_upper_bound_per_read')}
                rows.append(row);predictions.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');predictions.flush()
            print(json.dumps({'case_complete':case['dataset']+'|'+case['case_id'],'cone_status':fit['status'],'fit_seconds':elapsed,'fits':fits}),flush=True)
    if fits!=plan['expected_new_fits'] or len(rows)!=plan['expected_prediction_rows']:raise ValueError('All planned attempts and prediction rows required')
    legacy=summarize(rows,plan);aggregate=[]
    for dataset in plan['datasets']:
        metric={r['method']:r for r in legacy['metrics'] if r['dataset']==dataset};primary=metric[plan['primary_method']]
        complete=primary['converged_pools']==plan['datasets'][dataset]['expected_pools']
        aggregate.append({'dataset':dataset,'all_primary_pools_certified':complete,'better_than_controls':{m:bool(complete and primary['RMSE_all_feasible']<metric[m]['RMSE_all_feasible']) for m in plan['controls']}})
    summary={'actual_new_fits':fits,'actual_prediction_rows':len(rows),'all_original_free_replays':all(replays),'all_certified_nested_likelihoods':all(nesting),
        'certified_nested_likelihoods_checked':len(nesting),'new_cone_attempt_seconds':new_seconds,'inherited_outer_fit_seconds':inherited_seconds,
        'seconds':perf_counter()-started,'aggregate_comparisons':aggregate,'legacy_donor_gates_are_diagnostic_only':True,
        'user_success_rule':'Majority of existing benchmarks improves overall, without a required large margin on every benchmark; native CellBench/GSE results evaluated separately',
        'both_cohorts_development':True,'new_benchmark':False,'novel_algorithm_claim':False,**legacy}
    write_json(output/'summary.json',summary);write_json(output/'cases.json',[{k:c[k] for k in ['dataset','case_id','donor','condition','types','truth','genes']} for c in cases])
    if not all(replays) or not all(nesting):raise RuntimeError('Original/nested replay failed; attempts retained')
    return summary
