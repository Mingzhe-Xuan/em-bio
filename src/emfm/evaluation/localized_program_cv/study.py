"""Complete same-benchmark score/fit records, including unsupported candidates."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.models.localized_program_cv import candidate_catalogue,balanced_folds,fit_training_models,heldout_score,select_model
from emfm.models.program_profile import source_partition,matched_random_partition
from emfm.models.gene_context import context_bases
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_template_ecme
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from .summary import summarize


def _choose_full(catalogue,models,prefix,tolerance):
    choices=[]
    for c in catalogue:
        if not c['eligible']:continue
        key='stable' if c['name']=='stable' else prefix+'_'+c['name'];fit=models[key]['fit']
        if not fit['converged']:return {'converged':False,'selected':None,'status':'incomplete_full_fits'}
        choices.append((c['name'],fit['negative_log_score_per_read']))
    best=min(loss for _,loss in choices)
    return {'converged':True,'selected':next(name for name,loss in choices if loss<=best+tolerance),'status':'complete_full_fits'}


def run_localized_program_cv(cases,plan,output,*,parent_profile_fits=None):
    started=perf_counter();output=Path(output);settings=ProgramFitSettings(**plan['fit_settings'])
    if len(cases)!=plan['expected_pools'] or len({(c['dataset'],c['case_id']) for c in cases})!=len(cases):raise ValueError('Complete original unique cases required')
    for dataset,rule in plan['datasets'].items():
        selected=[c for c in cases if c['dataset']==dataset]
        if len(selected)!=rule['expected_pools'] or len({c['donor'] for c in selected})!=rule['expected_donors']:raise ValueError('Original biological unit counts required')
    if any((output/name).exists() for name in ('fit-events.jsonl.gz','predictions.jsonl','fold-scores.jsonl.gz')):raise FileExistsError('Fresh localized-response output required')
    rows=[];audits=[];arrays={};replays=[];profile_replays=[];events_count=0;expected_events=0;optimizer_starts=0;source_seconds=0.;source_errors=0;cv_fit_errors=0;infinite_scores=0;event_seconds=0.
    with gzip.open(output/'fit-events.jsonl.gz','xt',encoding='utf-8') as events,gzip.open(output/'fold-scores.jsonl.gz','xt',encoding='utf-8') as scores_file,(output/'predictions.jsonl').open('x') as predictions:
        for index,case in enumerate(cases):
            identity={k:case[k] for k in ('dataset','case_id','donor','condition','types')};before=perf_counter()
            seed=int.from_bytes(hashlib.sha256((str(plan['seed'])+'|'+case['dataset']+'|'+case['case_id']).encode()).digest()[:8],'big')
            fold_seed=int.from_bytes(hashlib.sha256((str(plan['fold_seed'])+'|'+case['dataset']+'|'+case['case_id']).encode()).digest()[:8],'big')
            zero=TemplateGeneContext(case['observed'],case['reference'],np.empty((len(case['observed']),0)));parent=case['parent_free_fit'];joint=np.asarray(parent['joint_weights']).reshape(-1)
            answer=zero.evaluate(joint,np.empty(0));replays.append(abs(answer['negative_log_score_per_read']-parent['negative_log_score_per_read'])<=1e-10 and np.allclose(zero.type_fractions(joint),parent['weights'],rtol=0,atol=1e-10))
            catalogues={};parts={};cv={};source_error=None;full={};timing={'cv':0.,'full':0.}
            try:
                group,group_audit=source_partition(case['reference'],plan['source_groups']);random=matched_random_partition(group,seed=seed)
                fold,fold_audit=balanced_folds(group,random,seed=fold_seed)
                arrays['case'+str(index)+'_source']=group;arrays['case'+str(index)+'_random']=random;arrays['case'+str(index)+'_fold']=fold
                for prefix,labels in [('source',group),('random',random)]:
                    catalogues[prefix]=candidate_catalogue(labels,minimum_genes=plan['minimum_response_genes'])
                    for c in catalogues[prefix]:
                        if c['eligible'] and c['name']!='stable':parts[prefix+'_'+c['name']]=c['partition']
                audit={**identity,'source_groups':group_audit,'paired_gene_folds':fold_audit,
                    'catalogues':{prefix:[{k:v for k,v in c.items() if k!='partition'} for c in catalogue] for prefix,catalogue in catalogues.items()},'source_inputs_only':True}
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as error:
                source_error=type(error).__name__+': '+str(error);source_errors+=1;audit={**identity,'source_error':source_error,'source_inputs_only':True};parts={};catalogues={}
            source_seconds+=perf_counter()-before;audits.append(audit)
            def record(stage):
                def emit(event):
                    nonlocal events_count,optimizer_starts,event_seconds
                    events_count+=1;optimizer_starts+=len(event['fit'].get('trials',[]))
                    event_seconds+=event['attempt_wall_seconds']
                    events.write(json.dumps({**identity,'stage':stage,**event},default=serializable,allow_nan=False)+'\n');events.flush()
                return emit
            if source_error is None:
                expected_events+=5+3*len(parts);fold_scores={'source':[],'random':[]};before=perf_counter()
                for which in range(2):
                    train=np.flatnonzero(fold!=which);held=np.flatnonzero(fold==which)
                    models,_=fit_training_models(case['observed'][train],case['reference'],train,parts,seed=(seed+which+1)%(2**64),settings=settings,seed_floor=plan['seed_floor'],record_fit=record('gene_fold_'+str(which)))
                    for prefix,catalogue in catalogues.items():
                        for c in catalogue:
                            if not c['eligible']:continue
                            key='stable' if c['name']=='stable' else prefix+'_'+c['name']
                            score={**identity,'family':prefix,'candidate':c['name'],'fold':which,**heldout_score(case['observed'][held],case['reference'],held,models[key])}
                            cv_fit_errors+=int(not score['fit_converged']);infinite_scores+=int(score['score_status']=='infinite_proper_loss')
                            fold_scores[prefix].append(score);scores_file.write(json.dumps(score,default=serializable,allow_nan=False)+'\n');scores_file.flush()
                for prefix in catalogues:cv[prefix]=select_model(catalogues[prefix],fold_scores[prefix],tolerance=plan['selection_tolerance'])
                timing['cv']=perf_counter()-before
            else:expected_events+=2
            before=perf_counter();full_parts={**parts,**({'full4':group} if source_error is None else {})}
            full,full_info=fit_training_models(case['observed'],case['reference'],np.arange(len(case['observed'])),full_parts,seed=seed,settings=settings,seed_floor=plan['seed_floor'],record_fit=record('full_panel'))
            timing['full']=perf_counter()-before
            raw=full['stable']['fit'];old_started=perf_counter()
            try:
                if not raw['converged']:raise RuntimeError('New full-panel strict seed unavailable')
                basis=context_bases(case['reference'],sign_seed=seed)[0]['mean_log_covariance']
                old=fit_template_ecme(TemplateGeneContext(case['observed'],case['reference'],basis),settings=settings,initial_joint_weights=full_info['starts'][1])
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as error:old={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
            old_seconds=perf_counter()-old_started;record('full_panel')({'candidate':'old_log_context','fit':old,'attempt_wall_seconds':old_seconds})
            selection={}
            if source_error is None:
                for prefix in catalogues:
                    in_sample=_choose_full(catalogues[prefix],full,prefix,plan['selection_tolerance']);selection[prefix]={'cv':cv[prefix],'in_sample':in_sample}
                    if not in_sample['converged']:selection[prefix]['cv']={**cv[prefix],'converged':False,'status':'incomplete_full_candidate_fits'}
            for method in plan['methods']:
                selected_name=None;status_override=None
                if method=='raw_free':fit=raw;elapsed=next(e['attempt_wall_seconds'] for e in full_info['events'] if e['candidate']=='stable')
                elif method=='old_log_context':fit=old;elapsed=old_seconds
                elif method=='program_4':fit=full.get('full4',{}).get('fit',{'converged':False,'status':'source_unavailable'});elapsed=next((e['attempt_wall_seconds'] for e in full_info['events'] if e['candidate']=='full4'),0.)
                else:
                    prefix='random' if method.startswith('random_') else 'source';mode='in_sample' if method.endswith('in_sample') else 'cv';choice=selection.get(prefix,{}).get(mode)
                    if choice is not None and choice['converged']:
                        selected_name=choice['selected'];key='stable' if selected_name=='stable' else prefix+'_'+selected_name;fit=full[key]['fit']
                    else:fit={'converged':False,'status':'source_or_selection_failure','error':source_error or (choice or {}).get('status')}
                    # CV/full source and control fits share a cache; summary reports union cost separately.
                    elapsed=timing['full']+(timing['cv'] if mode=='cv' else 0.)
                prediction=fit.get('weights');mse=float(np.mean((np.asarray(prediction)-case['truth'])**2)) if prediction is not None else None
                row={**identity,'method':method,'prediction':prediction,'UMI_source_truth':case['truth'],'MSE':mse,'converged':bool(fit['converged']),'status':fit['status'],
                    'selected_candidate':selected_name,'attempt_wall_seconds':elapsed,'costs_shared_between_localized_methods':method not in ('raw_free','old_log_context','program_4'),'target_truth_used_for_fit_or_selection':False}
                rows.append(row);predictions.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');predictions.flush()
            if parent_profile_fits is not None:
                for method,fit in [('raw_free',raw),('old_log_context',old),('program_4',full.get('full4',{}).get('fit'))]:
                    p=parent_profile_fits[(case['dataset'],case['case_id'],method)]
                    profile_replays.append(fit is not None and fit['converged']==p['converged'] and abs(fit['negative_log_score_per_read']-p['negative_log_score_per_read'])<=1e-8 and np.allclose(fit['weights'],p['weights'],rtol=0,atol=plan['parent_fraction_replay_tolerance']))
            write_json(output/('case'+str(index).zfill(3)+'-selection.json'),{**identity,'source_error':source_error,'selection':selection,'cache_timings':timing})
            print(json.dumps({'case_complete':case['dataset']+'|'+case['case_id'],'prediction_rows':len(rows),'fit_events':events_count}),flush=True)
    if len(rows)!=plan['expected_prediction_rows'] or events_count!=expected_events:raise ValueError('Complete method and fit-attempt denominators required')
    np.savez_compressed(output/'source-groups-and-gene-folds.npz',**arrays);write_json(output/'source-catalogue-audits.json',audits)
    write_json(output/'cases.json',[{k:c[k] for k in ('dataset','case_id','donor','condition','types','truth','genes')} for c in cases])
    summary={'actual_prediction_rows':len(rows),'fit_attempt_events':events_count,'expected_fit_attempt_events':expected_events,'profiled_multistart_trials':optimizer_starts,
        'source_errors':source_errors,'CV_training_fit_failures':cv_fit_errors,'infinite_proper_scores':infinite_scores,'all_original_parent_free_replays':all(replays),
        'all_prior_profile_control_replays':all(profile_replays) if parent_profile_fits is not None else None,'prior_profile_replay_count':len(profile_replays),
        'source_seconds':source_seconds,'distinct_fit_attempt_seconds':event_seconds,'seconds':perf_counter()-started,'no_new_dataset_or_observation':True,'original_post_response_RNA_truth':True,
        'CV_gene_folds_are_not_independent_donors':True,'both_cohorts_development':True,'novel_likelihood_or_CV_claim':False,**summarize(rows,plan)}
    write_json(output/'summary.json',summary)
    if not all(replays) or (parent_profile_fits is not None and not all(profile_replays)):raise RuntimeError('Original/prior target control replay failed; results retained but completion withheld')
    return summary
