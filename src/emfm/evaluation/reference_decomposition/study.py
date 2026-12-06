"""Test one common environment per sample versus duplicated template context."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.evaluation.template_context_validation.study import own_sign_control
from emfm.models.gene_context import context_bases
from emfm.models.reference_decomposition import decompose_reference
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.models.template_gene_context import TemplateGeneContext,fit_template_gene_context
from emfm.models.template_gene_context.ecme import fit_strict_free,fit_template_ecme
from .summary import summarize


def run_reference_decomposition(cases,plan,output):
    output=Path(output);started=perf_counter();settings=ProgramFitSettings(**plan['fit_settings'])
    if any((output/name).exists() for name in ['fit-traces.jsonl','predictions.jsonl','summary.json']):raise FileExistsError('Fresh decomposition output required')
    if len(cases)!=plan['expected_pools'] or len({(c['dataset'],c['case_id']) for c in cases})!=len(cases):raise ValueError('Complete unique original pools required')
    if any(sum(c['dataset']==name for c in cases)!=rule['expected_pools'] for name,rule in plan['datasets'].items()):raise ValueError('Frozen dataset pool denominators required')
    fits=[];rows=[];audits=[];seeds=[];replays=[];preparation_seconds=0.
    with (output/'fit-traces.jsonl').open('x') as trace,(output/'predictions.jsonl').open('x') as predictions:
        for case in cases:
            before=perf_counter();alternatives,audit=decompose_reference(case['reference'])
            sign_seed=int.from_bytes(hashlib.sha256((str(plan['sign_seed'])+'|'+case['case_id']).encode()).digest()[:8],'big')
            bases,spectrum=context_bases(alternatives['raw'],sign_seed=sign_seed);basis=bases['mean_log_covariance'];sign=own_sign_control(basis,seed=sign_seed)
            zero=TemplateGeneContext(case['observed'],alternatives['raw'],np.empty((len(case['observed']),0)),prior_precision=plan['prior_precision'])
            parent=case['parent_free_fit'];joint=np.asarray(parent['joint_weights']).reshape(-1);answer=zero.evaluate(joint,np.empty(0))
            replays.append(abs(answer['negative_log_score_per_read']-parent['negative_log_score_per_read'])<=1e-10 and np.allclose(zero.type_fractions(joint),parent['weights'],rtol=0,atol=1e-10))
            audits.append({'case_id':case['case_id'],'dataset':case['dataset'],'selected_gene_positions':case['genes'],'training_audit':case['training_audit'],**audit,**spectrum,
                'original_raw_context_basis':basis,'own_sign_basis':sign,'references':alternatives})
            preparation_seconds+=perf_counter()-before;family_seeds={}
            for method,spec in plan['methods'].items():
                family=spec['reference'];info={k:case[k] for k in ['dataset','case_id','donor','condition','types']};info.update(method=method,fit_id=case['dataset']+'|'+case['case_id']+'|'+method)
                chosen=np.empty((len(case['observed']),0)) if spec['basis']=='fixed' else sign if spec['basis']=='sign' else basis;before=perf_counter()
                try:
                    prepared=TemplateGeneContext(case['observed'],alternatives[family],chosen,prior_precision=plan['prior_precision'])
                    if spec['basis']=='fixed':fit=fit_strict_free(prepared,settings=settings)
                    elif family not in family_seeds:raise RuntimeError('New strict family seed unavailable')
                    elif spec['solver']=='ecme':fit=fit_template_ecme(prepared,settings=settings,initial_joint_weights=family_seeds[family])
                    else:fit=fit_template_gene_context(prepared,solver='direct',settings=settings,initial_joint_weights=family_seeds[family])
                except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
                    fit={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
                fit={**info,**fit,'attempt_wall_seconds':perf_counter()-before};fits.append(fit)
                if spec['basis']=='fixed' and 'joint_weights' in fit:
                    seed=np.maximum(np.asarray(fit['joint_weights']).reshape(-1),plan['seed_floor']);seed/=seed.sum();family_seeds[family]=seed
                    seeds.append({'dataset':case['dataset'],'case_id':case['case_id'],'reference_family':family,'source_fit_id':fit['fit_id'],'initial_joint_weights':seed,'selection_uses_target_truth':False})
                prediction=fit.get('weights');error=np.asarray(prediction)-case['truth'] if prediction is not None else None
                row={**info,'prediction':prediction,'UMI_source_truth':case['truth'],'RMSE':float(np.sqrt(np.mean(error**2))) if error is not None else None,
                    'converged':fit['converged'],'status':fit['status'],'penalized_objective_per_read':fit.get('penalized_objective_per_read'),'target_pure_type_inputs_used_for_fit':False,'oracle':False}
                rows.append(row);trace.write(json.dumps(fit,default=serializable,allow_nan=False)+'\n');trace.flush();predictions.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');predictions.flush()
            print(json.dumps({'case_complete':case['dataset']+'|'+case['case_id'],'fit_calls':len(fits)}),flush=True)
    if len(fits)!=plan['expected_fit_calls'] or len(rows)!=plan['expected_prediction_rows']:raise ValueError('Complete frozen fits/predictions required')
    write_json(output/'reference-decomposition-audit.json',audits);write_json(output/'strict-family-seeds.json',seeds)
    write_json(output/'cases.json',[{k:c[k] for k in ['dataset','case_id','donor','condition','types','truth','genes']} for c in cases])
    summary={'scope':plan['scope'],'actual_fits':len(fits),'prediction_rows':len(rows),'observed_pools':len(cases),'new_paid_family_seeds':len(seeds),
        'all_parent_free_replays':bool(all(replays)),'fit_exceptions':sum(f['status']=='fit_exception' for f in fits),'preparation_seconds':preparation_seconds,
        'new_attempt_seconds':sum(f['attempt_wall_seconds'] for f in fits),'seconds':perf_counter()-started,
        'inner_solver_calls':sum(f.get('inner_solver_calls',0) for f in fits),'known_inner_objective_evaluations':sum(f.get('known_inner_objective_evaluations',0) for f in fits),
        'unknown_inner_cost_steps':sum(f.get('unknown_inner_cost_steps',0) for f in fits),'unknown_Q_cost_steps':sum(f.get('unknown_Q_cost_steps',0) for f in fits),
        'both_cohorts_now_development':True,'independent_validation_claim':False,'novel_algorithm_claim':False,'target_pure_type_information_enters_fit':False,**summarize(rows,fits,plan)}
    write_json(output/'summary.json',summary)
    if not all(replays) or len(seeds)!=3*len(cases):raise RuntimeError('Parent free replay or strict family seeds unavailable; outputs retained but completion withheld')
    return summary
