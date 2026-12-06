"""Direct source-fraction risk diagnostic on the original frozen cases."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.evaluation.program_profile.study import summarize
from emfm.models.source_fraction_risk import inner_donor_cases,select_source_risk
from emfm.models.program_profile import source_partition
from emfm.models.localized_program_cv import fit_training_models
from emfm.models.gene_context import context_bases
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_template_ecme
from emfm.models.shared_program_deconvolution import ProgramFitSettings


def _inner_fits(inner,plan,seed):
    y,r=inner['observed'],inner['reference'];settings=ProgramFitSettings(**plan['fit_settings']);before=perf_counter()
    try:
        groups,audit=source_partition(r,plan['source_groups']);parts={'program_4':groups};error=None
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        parts={};audit={};error=type(exc).__name__+': '+str(exc)
    partition_seconds=perf_counter()-before
    models,info=fit_training_models(y,r,np.arange(len(y)),parts,seed=seed,settings=settings,seed_floor=plan['seed_floor'])
    events=[{**e,'candidate':'raw_free' if e['candidate']=='stable' else e['candidate']} for e in info['events']]
    if not parts:events.append({'candidate':'program_4','fit':{'converged':False,'status':'source_partition_failed','error':error},'attempt_wall_seconds':0.})
    before=perf_counter()
    try:
        if info['starts'] is None:raise RuntimeError('Fresh inner strict seed unavailable')
        basis=context_bases(r,sign_seed=seed)[0]['mean_log_covariance']
        old=fit_template_ecme(TemplateGeneContext(y,r,basis),settings=settings,initial_joint_weights=info['starts'][1])
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        old={'converged':False,'status':'fit_exception','error':type(exc).__name__+': '+str(exc)}
    events.append({'candidate':'old_log_context','fit':old,'attempt_wall_seconds':perf_counter()-before})
    return events,{'source_partition':audit,'source_partition_error':error,'source_partition_seconds':partition_seconds}


def run_source_fraction_risk(cases,plan,output,*,parent_profile_fits):
    output=Path(output);started=perf_counter();rows=[];scores=[];selections=[];audits=[];replays=[];events_count=0;new_fit_seconds=0.;partition_seconds=0.;inherited_seconds=0.
    keys={(c['dataset'],c['case_id']) for c in cases}
    if len(cases)!=plan['expected_pools'] or len(keys)!=len(cases):raise ValueError('Complete unique original cases required')
    expected_parent={(d,c,m) for d,c in keys for m in plan['candidates']}
    if set(parent_profile_fits)!=expected_parent:raise ValueError('Complete exact frozen outer fits required')
    for dataset,rule in plan['datasets'].items():
        chosen=[c for c in cases if c['dataset']==dataset]
        if len(chosen)!=rule['expected_pools'] or len({c['donor'] for c in chosen})!=rule['expected_donors']:raise ValueError('Original biological units required')
    if any((output/p).exists() for p in ['inner-fit-events.jsonl.gz','inner-fraction-scores.jsonl','predictions.jsonl']):raise FileExistsError('Fresh output required')
    with gzip.open(output/'inner-fit-events.jsonl.gz','xt',encoding='utf-8') as trace,(output/'inner-fraction-scores.jsonl').open('x') as risk_file:
        for case in cases:
            identity={k:case[k] for k in ['dataset','case_id','donor','condition','types']}
            donor_names=case['training_audit']['training_donors'];count=case['training_counts'];pseudo=plan['reference_pseudocount'][case['dataset']]
            normalized=count+pseudo;normalized=np.transpose(normalized/normalized.sum(axis=1,keepdims=True),(1,2,0))
            if not np.allclose(normalized,case['reference'],rtol=0,atol=1e-14):raise ValueError('Original source reference must replay before internal splits')
            inner_cases=inner_donor_cases(count,donor_names,excluded_query_donor=case['donor'],pseudocount=pseudo)
            local_scores=[];before=perf_counter()
            for inner in inner_cases:
                seed=int.from_bytes(hashlib.sha256((str(plan['seed'])+'|'+case['dataset']+'|'+case['case_id']+'|'+inner['inner_query_donor']).encode()).digest()[:8],'big')
                events,audit=_inner_fits(inner,plan,seed);partition_seconds+=audit['source_partition_seconds']
                if {e['candidate'] for e in events}!=set(plan['candidates']) or len(events)!=len(plan['candidates']):raise ValueError('Complete unique internal fits required')
                inner_id={**identity,'inner_query_donor':inner['inner_query_donor'],'inner_reference_donors':inner['inner_reference_donors']}
                audits.append({**inner_id,**audit,'known_source_panel_UMIs':int(inner['observed'].sum()),'outer_query_used':False,'panel_selected_before_inner_split':True})
                for event in events:
                    fit=event['fit'];prediction=fit.get('weights');mse=None
                    if prediction is not None:
                        prediction=np.asarray(prediction,float)
                        if prediction.shape!=inner['known_source_RNA_truth'].shape or not np.isfinite(prediction).all() or np.min(prediction)<-1e-10 or abs(prediction.sum()-1)>1e-8:raise ValueError('Feasible inner RNA fractions required')
                        mse=float(np.mean((prediction-inner['known_source_RNA_truth'])**2))
                    score={**inner_id,'candidate':event['candidate'],'prediction':prediction,'known_source_RNA_truth':inner['known_source_RNA_truth'],
                        'MSE':mse,'converged':bool(fit['converged']),'status':fit['status'],'panel_UMIs':int(inner['observed'].sum())}
                    local_scores.append(score);scores.append(score);risk_file.write(json.dumps(score,default=serializable,allow_nan=False)+'\n');risk_file.flush()
                    trace.write(json.dumps({**inner_id,**event},default=serializable,allow_nan=False)+'\n');trace.flush();events_count+=1;new_fit_seconds+=event['attempt_wall_seconds']
            elapsed=perf_counter()-before;selection=select_source_risk(local_scores,plan['candidates'],donor_names,tolerance=plan['selection_tolerance'])
            selections.append({**identity,**selection,'inner_attempt_wall_seconds':elapsed})
            # Only this point, after source-only selection, receives the outer evaluation truth.
            zero=TemplateGeneContext(case['observed'],case['reference'],np.empty((len(case['observed']),0)));old=case['parent_free_fit'];joint=np.asarray(old['joint_weights']).reshape(-1)
            answer=zero.evaluate(joint,np.empty(0))
            replays.append(abs(answer['negative_log_score_per_read']-old['negative_log_score_per_read'])<=1e-10 and np.allclose(zero.type_fractions(joint),old['weights'],rtol=0,atol=1e-10))
            available={}
            for candidate in plan['candidates']:
                parent=parent_profile_fits[case['dataset'],case['case_id'],candidate];fit=parent['fit'];prediction=np.asarray(fit['weights'],float)
                if not fit['converged'] or prediction.shape!=case['truth'].shape or not np.isfinite(prediction).all() or np.min(prediction)<-1e-10 or abs(prediction.sum()-1)>1e-8:raise ValueError('All inherited outer fits must be certified fractions')
                if candidate=='raw_free' and not np.allclose(prediction,old['weights'],rtol=0,atol=plan['parent_fraction_replay_tolerance']):raise ValueError('Inherited raw control replay failed')
                available[candidate]=parent;inherited_seconds+=parent['attempt_wall_seconds']
            for method in plan['methods']:
                selected=selection['selected'] if method==plan['primary_method'] else method
                fit=available[selected]['fit'] if selected is not None else {'converged':False,'status':selection['status']}
                prediction=fit.get('weights');mse=float(np.mean((np.asarray(prediction)-case['truth'])**2)) if prediction is not None else None
                cost=elapsed+sum(p['attempt_wall_seconds'] for p in available.values()) if method==plan['primary_method'] else available[method]['attempt_wall_seconds']
                rows.append({**identity,'method':method,'prediction':prediction,'UMI_source_truth':case['truth'],'MSE':mse,'converged':bool(fit['converged']),
                    'status':fit['status'],'selected_candidate':selected if method==plan['primary_method'] else None,'attempt_wall_seconds':cost,
                    'target_truth_used_for_fit_or_selection':False,'outer_fit_reused':True})
            print(json.dumps({'case_complete':case['dataset']+'|'+case['case_id'],'inner_fits':events_count,'source_choice':selection['selected']}),flush=True)
    if events_count!=plan['expected_inner_fits'] or len(audits)!=plan['expected_inner_cases'] or len(rows)!=plan['expected_prediction_rows']:raise ValueError('Frozen complete fit/prediction denominator required')
    with (output/'predictions.jsonl').open('x') as stream:
        for r in rows:stream.write(json.dumps(r,default=serializable,allow_nan=False)+'\n')
    write_json(output/'source-selections.json',selections);write_json(output/'inner-source-audits.json',audits)
    write_json(output/'cases.json',[{k:c[k] for k in ['dataset','case_id','donor','condition','types','truth','genes']} for c in cases])
    summary={'actual_inner_fits':events_count,'inner_cases':len(audits),'actual_prediction_rows':len(rows),'inner_failed_fits':sum(not r['converged'] for r in scores),
        'all_original_parent_free_replays':all(replays),'inherited_outer_fits':len(parent_profile_fits),'inherited_outer_fit_seconds':inherited_seconds,
        'new_inner_fit_seconds':new_fit_seconds,'source_partition_seconds':partition_seconds,'seconds':perf_counter()-started,
        'choices':[{ 'dataset':d,'counts':{c:sum(s['selected']==c for s in selections if s['dataset']==d) for c in plan['candidates']},
            'failed_selections':sum(not s['converged'] for s in selections if s['dataset']==d)} for d in plan['datasets']],
        'new_benchmark':False,'both_cohorts_development':True,'standard_CV_is_not_a_novel_algorithm':True,'source_donors_are_not_new_independent_patients':True,**summarize(rows,plan)}
    write_json(output/'summary.json',summary)
    if not all(replays):raise RuntimeError('Frozen parent replay failed, outputs retained')
    return summary
