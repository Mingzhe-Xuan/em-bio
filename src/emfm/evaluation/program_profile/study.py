"""Training-only grouping; fixed complete denominators and all failures retained."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.models.program_profile import ProgramProfile,fit_program_profile,source_partition,matched_random_partition
from emfm.models.gene_context import context_bases
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free,fit_template_ecme


def summarize(rows,plan):
    metrics=[];gates=[];lookup={(r['dataset'],r['case_id'],r['method']):r for r in rows}
    for dataset,rule in plan['datasets'].items():
        cohort=[r for r in rows if r['dataset']==dataset];donors=sorted({r['donor'] for r in cohort})
        for method in plan['methods']:
            selected=[r for r in cohort if r['method']==method];valid=[r for r in selected if r['MSE'] is not None];effects=[]
            for donor in donors:
                subset=[r for r in selected if r['donor']==donor];difference={}
                for control in plan['controls']:
                    pairs=[(r,lookup[(dataset,r['case_id'],control)]) for r in subset]
                    difference[control]=float(np.mean([a['MSE']-b['MSE'] for a,b in pairs])) if pairs and all(a['converged'] and b['converged'] and a['MSE'] is not None and b['MSE'] is not None for a,b in pairs) else None
                effects.append({'donor':donor,'MSE_differences':difference})
            metric={'dataset':dataset,'method':method,'prediction_rows':len(selected),'converged_pools':sum(r['converged'] for r in selected),
                'feasible_pools':len(valid),'RMSE_all_feasible':float(np.sqrt(np.mean([r['MSE'] for r in valid]))) if valid else None,
                'attempt_seconds':sum(r['attempt_wall_seconds'] for r in selected),'donors':effects}
            metrics.append(metric)
            if method==plan['primary_method']:
                wins={c:sum(e['MSE_differences'][c] is not None and e['MSE_differences'][c]<0 for e in effects) for c in plan['controls']}
                all_certified=all(r['converged'] for r in cohort if r['method'] in plan['controls'])
                aggregate_better=all(len(valid)==rule['expected_pools'] and all(r['MSE'] is not None for r in cohort if r['method']==c)
                    and np.mean([r['MSE'] for r in valid])<np.mean([r['MSE'] for r in cohort if r['method']==c]) for c in plan['controls'])
                gates.append({'dataset':dataset,'primary_method':method,'donors_improved':wins,'all_controls_certified':all_certified,
                    'aggregate_better_than_all_controls':bool(aggregate_better),
                    'passes_development_gate':bool(len(valid)==rule['expected_pools'] and metric['converged_pools']>=rule['minimum_converged_pools'] and all_certified and aggregate_better and all(v>=rule['required_improved_donors'] for v in wins.values()))})
    return {'metrics':metrics,'development_gates':gates,'both_development_gates_pass':all(g['passes_development_gate'] for g in gates)}


def run_program_profile(cases,plan,output):
    output=Path(output);started=perf_counter();settings=ProgramFitSettings(**plan['fit_settings'])
    if len(cases)!=plan['expected_pools'] or len({(c['dataset'],c['case_id']) for c in cases})!=len(cases):raise ValueError('Complete original unique cases required')
    for dataset,rule in plan['datasets'].items():
        selected=[c for c in cases if c['dataset']==dataset]
        if len(selected)!=rule['expected_pools'] or len({c['donor'] for c in selected})!=rule['expected_donors']:raise ValueError('Original biological units required')
    if any((output/name).exists() for name in ('predictions.jsonl','fit-traces.jsonl.gz')):raise FileExistsError('Fresh fixed-benchmark output required')
    rows=[];replays=[];arrays={};source_audits=[];fit_calls=0;source_seconds=0.;optimizer_trials=0
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace,(output/'predictions.jsonl').open('x') as predictions:
        for i,case in enumerate(cases):
            seed=int.from_bytes(hashlib.sha256((str(plan['seed'])+'|'+case['dataset']+'|'+case['case_id']).encode()).digest()[:8],'big')
            zero=TemplateGeneContext(case['observed'],case['reference'],np.empty((len(case['observed']),0)))
            parent=case['parent_free_fit'];joint=np.asarray(parent['joint_weights']).reshape(-1);check=zero.evaluate(joint,np.empty(0))
            replays.append(abs(check['negative_log_score_per_read']-parent['negative_log_score_per_read'])<=1e-10 and np.allclose(zero.type_fractions(joint),parent['weights'],atol=1e-10,rtol=0))
            learned={};before=perf_counter()
            for count in plan['group_counts']:
                try:
                    labels,audit=source_partition(case['reference'],count);learned['program_'+str(count)]=labels;arrays['case'+str(i)+'_groups'+str(count)]=labels
                    if count==plan['primary_groups']:learned['random_'+str(count)]=matched_random_partition(labels,seed=seed);arrays['case'+str(i)+'_random'+str(count)]=learned['random_'+str(count)]
                    record={'eligible':True,**audit}
                except (ValueError,RuntimeError,FloatingPointError) as error:record={'eligible':False,'error':type(error).__name__+': '+str(error)}
                source_audits.append({'dataset':case['dataset'],'case_id':case['case_id'],'groups':count,'query_inputs_used':False,**record})
            source_seconds+=perf_counter()-before;starts=None
            for method in plan['methods']:
                info={key:case[key] for key in ('dataset','case_id','donor','condition','types')};before=perf_counter()
                try:
                    if method=='raw_free':
                        fit=fit_strict_free(zero,settings=settings)
                        if fit['converged']:
                            free=np.maximum(np.asarray(fit['joint_weights']).reshape(-1),plan['seed_floor']);free/=free.sum()
                            starts=[np.full(zero.types,1/zero.types),free,np.random.default_rng(seed).dirichlet(np.ones(zero.types))]
                    elif method=='old_log_context':
                        if starts is None:raise RuntimeError('Strict seed unavailable; no fallback')
                        basis=context_bases(case['reference'],sign_seed=seed)[0]['mean_log_covariance']
                        fit=fit_template_ecme(TemplateGeneContext(case['observed'],case['reference'],basis),settings=settings,initial_joint_weights=starts[1])
                    else:
                        if starts is None or method not in learned:raise RuntimeError('Frozen source partition or strict starts unavailable')
                        fit=fit_program_profile(ProgramProfile(case['observed'],case['reference'],learned[method]),starts,max_iterations=settings.max_iterations,score_tolerance=settings.score_tolerance)
                        optimizer_trials+=len(fit['trials'])
                except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as error:fit={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
                fit_calls+=1;elapsed=perf_counter()-before;prediction=fit.get('weights')
                mse=float(np.mean((np.asarray(prediction)-case['truth'])**2)) if prediction is not None else None
                row={**info,'method':method,'converged':bool(fit['converged']),'status':fit['status'],'prediction':prediction,'UMI_source_truth':case['truth'],
                    'MSE':mse,'attempt_wall_seconds':elapsed,'target_pure_type_information_used_for_fit':False}
                rows.append(row);trace.write(json.dumps({**info,'method':method,'fit':fit,'attempt_wall_seconds':elapsed},default=serializable,allow_nan=False)+'\n');trace.flush()
                predictions.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');predictions.flush()
            print(json.dumps({'case_complete':case['dataset']+'|'+case['case_id'],'fit_calls':fit_calls}),flush=True)
    if fit_calls!=plan['expected_fit_calls']:raise ValueError('All attempted fits must remain in denominator')
    np.savez_compressed(output/'partitions.npz',**arrays);write_json(output/'source-partition-audits.json',source_audits)
    write_json(output/'cases.json',[{k:c[k] for k in ('dataset','case_id','donor','condition','types','truth','genes')} for c in cases])
    summary={'actual_fits':fit_calls,'actual_prediction_rows':len(rows),'optimizer_multistart_trials':optimizer_trials,'source_partition_attempts':len(source_audits),
        'source_partition_failures':sum(not r['eligible'] for r in source_audits),'all_parent_free_replays':all(replays),'source_seconds':source_seconds,
        'seconds':perf_counter()-started,'fit_exceptions':sum(r['status']=='fit_exception' for r in rows),'no_new_benchmark':True,'new_observed_channels':False,
        'same_post_response_RNA_truth':True,'both_cohorts_development':True,'novel_likelihood_claim':False,**summarize(rows,plan)}
    write_json(output/'summary.json',summary)
    if not all(replays):raise RuntimeError('Original free target replay failed; all outputs retained')
    return summary
