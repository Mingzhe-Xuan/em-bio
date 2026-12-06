"""Optional cross-cell covariance under unchanged target likelihoods."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.models.cell_reliability import common_effect,cross_half_bases
from emfm.models.type_response_capacity.projection import split_cells
from emfm.models.gene_context import context_bases
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.models.template_gene_context import TemplateGeneContext,fit_template_gene_context
from emfm.models.template_gene_context.ecme import fit_strict_free,fit_template_ecme
from .summary import summarize


def run_cell_reliability(cases,plan,output):
    output=Path(output);started=perf_counter();settings=ProgramFitSettings(**plan['fit_settings'])
    if any((output/name).exists() for name in ['fit-traces.jsonl.gz','predictions.jsonl','summary.json']):raise FileExistsError('Fresh cell-reliability output required')
    if len(cases)!=plan['expected_pools'] or len({(c['dataset'],c['case_id']) for c in cases})!=len(cases):raise ValueError('Complete unique original cases required')
    for dataset,rule in plan['datasets'].items():
        selected=[c for c in cases if c['dataset']==dataset]
        if len(selected)!=rule['expected_pools'] or len({c['donor'] for c in selected})!=rule['expected_donors']:raise ValueError('Frozen biological units required')
    fits=[];rows=[];source_fits=[];arrays={};replays=[];seeds=[];preparation_seconds=0.
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace,(output/'predictions.jsonl').open('x') as predictions,(output/'source-covariance-audits.jsonl').open('x') as source_log:
        for index,case in enumerate(cases):
            before=perf_counter();sign_seed=int.from_bytes(hashlib.sha256((str(plan['sign_seed'])+'|'+case['case_id']).encode()).digest()[:8],'big')
            old_bases,_=context_bases(case['reference'],sign_seed=sign_seed);log_basis=old_bases['mean_log_covariance'];new_bases={}
            zero=TemplateGeneContext(case['observed'],case['reference'],np.empty((len(case['observed']),0)),prior_precision=plan['prior_precision'])
            parent=case['parent_free_fit'];joint=np.asarray(parent['joint_weights']).reshape(-1);answer=zero.evaluate(joint,np.empty(0))
            replays.append(bool(case['training_counts_replay_original_reference'] and abs(answer['negative_log_score_per_read']-parent['negative_log_score_per_read'])<=1e-10 and np.allclose(zero.type_fractions(joint),parent['weights'],rtol=0,atol=1e-10)))
            for p,(variant,spec) in enumerate(plan['source_variants'].items()):
                source_started=perf_counter();key='case'+str(index).zfill(3)+'_v'+str(p);basis_audit={};split_audits=[]
                try:
                    halves={'A':[],'B':[]}
                    for donor,groups in zip(case['training_audit']['training_donors'],case['source_cells']):
                        if donor==case['donor']:raise ValueError('Whole query donor must be excluded')
                        values,audit=split_cells(groups,case_id=case['dataset']+'|'+donor+'|'+case['condition'],seed=spec['split_seed'])
                        for name in halves:halves[name].append(values[name])
                        split_audits.append({'source_donor':donor,'types':audit})
                    a,b=[np.stack(halves[name],axis=2) for name in ['A','B']]
                    if not np.array_equal(a+b,np.transpose(case['training_counts'],(1,2,0))):raise ValueError('Source cell halves must replay frozen counts')
                    a,b=[common_effect(value,pseudocount=spec['pseudocount']) for value in [a,b]]
                    choices,basis_audit=cross_half_bases(a,b,log_basis,sign_seed=sign_seed+p)
                    arrays[key+'_common_A']=a;arrays[key+'_common_B']=b
                    for name,basis in choices.items():arrays[key+'_'+name]=basis
                    if basis_audit['eligible']:new_bases[variant]=choices
                    source={'converged':basis_audit['eligible'],'status':basis_audit['status']}
                except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
                    source={'converged':False,'status':'source_fit_exception','error':type(error).__name__+': '+str(error)}
                record={**{k:case[k] for k in ['dataset','case_id','donor','condition']},'source_variant':variant,**spec,'training_donors':case['training_audit']['training_donors'],
                    'selected_gene_positions':case['genes'],**source,'basis_audit':basis_audit,'cell_split_audits':split_audits,
                    'source_attempt_wall_seconds':perf_counter()-source_started,'array_key_prefix':key,'target_pure_type_information_used':False}
                source_fits.append(record);source_log.write(json.dumps(record,default=serializable,allow_nan=False)+'\n');source_log.flush()
            preparation_seconds+=perf_counter()-before;seed=None
            for method,spec in plan['methods'].items():
                info={k:case[k] for k in ['dataset','case_id','donor','condition','types']};info.update(method=method,fit_id=case['dataset']+'|'+case['case_id']+'|'+method);before=perf_counter()
                try:
                    if spec['basis']=='fixed':chosen=np.empty((len(case['observed']),0))
                    elif spec['basis']=='log_mean':chosen=log_basis
                    elif spec['source_variant'] not in new_bases:raise RuntimeError('Source cross-cell directions unavailable or ineligible; no alternate context allowed')
                    else:chosen=new_bases[spec['source_variant']][spec['basis']]
                    prepared=TemplateGeneContext(case['observed'],case['reference'],chosen,prior_precision=plan['prior_precision'])
                    if spec['basis']=='fixed':fit=fit_strict_free(prepared,settings=settings)
                    elif seed is None:raise RuntimeError('New strict free seed unavailable; no parent or truth-derived seed')
                    elif chosen.shape[1]==0:fit=fit_strict_free(prepared,settings=settings)
                    elif spec['solver']=='ecme':fit=fit_template_ecme(prepared,settings=settings,initial_joint_weights=seed)
                    else:fit=fit_template_gene_context(prepared,solver='direct',settings=settings,initial_joint_weights=seed)
                except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
                    fit={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
                fit={**info,**fit,'attempt_wall_seconds':perf_counter()-before};fits.append(fit)
                if method=='raw_free' and 'joint_weights' in fit:
                    seed=np.maximum(np.asarray(fit['joint_weights']).reshape(-1),plan['seed_floor']);seed/=seed.sum();seeds.append({'dataset':case['dataset'],'case_id':case['case_id'],'initial_joint_weights':seed,'selection_uses_target_truth':False})
                prediction=fit.get('weights');error=np.asarray(prediction)-case['truth'] if prediction is not None else None
                row={**info,'prediction':prediction,'UMI_source_truth':case['truth'],'RMSE':float(np.sqrt(np.mean(error**2))) if error is not None else None,
                    'converged':fit['converged'],'status':fit['status'],'penalized_objective_per_read':fit.get('penalized_objective_per_read'),'target_pure_type_inputs_used_for_fit':False,'oracle':False}
                rows.append(row);trace.write(json.dumps(fit,default=serializable,allow_nan=False)+'\n');trace.flush();predictions.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');predictions.flush()
            print(json.dumps({'case_complete':case['dataset']+'|'+case['case_id'],'target_fit_calls':len(fits),'source_covariance_calls':len(source_fits)}),flush=True)
    if len(fits)!=plan['expected_fit_calls'] or len(rows)!=plan['expected_prediction_rows'] or len(source_fits)!=plan['expected_source_fits']:raise ValueError('Complete frozen target and source denominators required')
    np.savez_compressed(output/'source-bases-and-halves.npz',**arrays);write_json(output/'strict-free-seeds.json',seeds)
    write_json(output/'cases.json',[{k:c[k] for k in ['dataset','case_id','donor','condition','types','truth','genes']} for c in cases])
    summary={'scope':plan['scope'],'actual_fits':len(fits),'prediction_rows':len(rows),'observed_pools':len(cases),'source_covariance_calls':len(source_fits),
        'source_covariance_eligible':sum(s['converged'] for s in source_fits),'source_fit_exceptions':sum(s['status']=='source_fit_exception' for s in source_fits),
        'source_attempt_seconds_included_in_preparation':sum(s['source_attempt_wall_seconds'] for s in source_fits),'preparation_seconds':preparation_seconds,
        'new_target_attempt_seconds':sum(f['attempt_wall_seconds'] for f in fits),'seconds':perf_counter()-started,'new_paid_free_seeds':len(seeds),
        'all_parent_free_replays':all(replays),'fit_exceptions':sum(f['status']=='fit_exception' for f in fits),
        'inner_solver_calls':sum(f.get('inner_solver_calls',0) for f in fits),'known_inner_objective_evaluations':sum(f.get('known_inner_objective_evaluations',0) for f in fits),
        'unknown_inner_cost_steps':sum(f.get('unknown_inner_cost_steps',0) for f in fits),'unknown_Q_cost_steps':sum(f.get('unknown_Q_cost_steps',0) for f in fits),
        'target_pure_type_information_enters_fit':False,'both_cohorts_now_development':True,'independent_validation_claim':False,'novel_algorithm_claim':False,**summarize(rows,fits,source_fits,plan)}
    write_json(output/'summary.json',summary)
    if not all(replays) or len(seeds)!=len(cases):raise RuntimeError('Original free replay or strict seeds unavailable; outputs retained but completion withheld')
    return summary
