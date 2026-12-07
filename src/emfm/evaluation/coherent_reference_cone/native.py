"""All original native folds and calibration roles; every attempted fit retained."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable, write_json
from emfm.evaluation.affine_reference_cone.native import _compact_fit
from emfm.models.affine_reference_cone import AffineReferenceCone, fit_affine_cone
from emfm.models.count_mixture import fit_count_mixture, rna_fractions_from_read_weights
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.models.deconvolution_baselines import source_yield_calibration, fraction_mse
from emfm.data.independent_task import logratio_source_yields
from .inputs import complete_group_profiles
from .fitting import fit_shared


def run_native_coherent(tasks,dataset,metadata,plan,output,*,reference_groups):
    output=Path(output);started=perf_counter();expected=plan['native_datasets'][dataset]['folds'];methods=plan['native_methods']
    if len(tasks)!=expected or len({t['fold'] for t in tasks})!=expected:raise ValueError('All original unique native folds required')
    cache={};geometries={};arrays={};audits=[];folds=[];calibrations=[];seconds={m:0. for m in methods};calls={m:0 for m in methods};nesting=[]
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace,gzip.open(output/'predictions.jsonl.gz','xt',encoding='utf-8') as predictions:
        for task in tasks:
            r,base,pooling,aligned,audit=complete_group_profiles(task,reference_groups[task['source']],metadata['pseudocount'])
            key=task['source']+'|'+hashlib.sha256(r.tobytes()+base.tobytes()+aligned.tobytes()).hexdigest()
            rows=np.concatenate([task['calibration'],task['evaluation']]);nc=len(task['calibration']);casekeys=[]
            if key not in geometries:
                geometry=AffineReferenceCone(task['counts'][rows[0]].toarray().ravel(),r,allow_fractional_counts=True,**plan['model_settings']);name='geometry'+str(len(geometries));geometries[key]=(geometry,name)
                arrays[name+'_reference']=r;arrays[name+'_baseline']=base;arrays[name+'_aligned_reference']=aligned;arrays[name+'_pooling_weights']=pooling
                arrays[name+'_independent_design']=geometry.design;arrays[name+'_independent_slices']=np.asarray([[s.start,s.stop] for s in geometry.slices])
                audits.append({'geometry':name,'source':task['source'],'first_fold':task['fold'],**audit})
                np.savez_compressed(output/'reference-geometries.npz',**arrays);write_json(output/'reference-audits.json',audits)
            geometry,name=geometries[key]
            for row in rows:
                y=task['counts'][row].toarray().ravel();casekey=(key,str(task['ids'][row]),hashlib.sha256(y.tobytes()).hexdigest());casekeys.append(casekey)
                if casekey in cache:continue
                answers={}
                for method in methods:
                    before=perf_counter()
                    try:
                        if method=='pooled_squarem':
                            fit=fit_count_mixture(y,base,solver='squarem',max_iter=metadata['count_settings']['max_iter'],tol=metadata['count_settings']['tolerance']);fit['status']='original_pooled_count';fit['negative_log_score_per_read']=fit['objective_history_per_read'][-1]
                        elif method=='template_strict':fit=fit_strict_free(TemplateGeneContext(y,r,np.empty((len(y),0))),settings=ProgramFitSettings(**plan['fit_settings']))
                        elif method=='independent_affine':
                            multi=answers['template_strict'][0]
                            if not multi['converged']:raise RuntimeError('Required multireference seed failed; no fallback')
                            fit=fit_affine_cone(geometry.with_counts(y,allow_fractional_counts=True),initial_joint_weights=np.asarray(multi['joint_weights']),certificate_norm_bound='sharp',**plan['cone_fit_settings'])
                        else:fit=fit_shared(y,base,aligned,method,plan,name+'|'+str(task['ids'][row]))
                    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:fit={'converged':False,'status':'fit_exception','error':type(exc).__name__+': '+str(exc)}
                    elapsed=perf_counter()-before;seconds[method]+=elapsed;calls[method]+=1;answers[method]=(fit,elapsed)
                    trace.write(json.dumps({'geometry':name,'sample_id':str(task['ids'][row]),'method':method,'fit':_compact_fit(fit),'attempt_wall_seconds':elapsed},default=serializable,allow_nan=False)+'\n');trace.flush()
                lower=answers['independent_affine'][0]
                for method in plan['shared_methods']:
                    if method not in answers:continue
                    fit=answers[method][0]
                    if lower['converged'] and 'negative_log_score_per_read' in fit:nesting.append(lower['negative_log_score_per_read']<=fit['negative_log_score_per_read']+2e-6)
                cache[casekey]=answers
                if len(cache)%20==0:
                    write_json(output/'fit-progress.json',{'unique_cases':len(cache),'fit_calls':calls,'fit_seconds':seconds,'qualified':{m:sum(v[m][0]['converged'] for v in cache.values()) for m in methods}})
                    print(json.dumps({'native_cases_complete':len(cache),'dataset':dataset}),flush=True)
            for method in methods:
                records=[cache[k][method][0] for k in casekeys];complete=all(r['converged'] for r in records);gain=None;pred=None
                if complete:
                    q=np.stack([r['weights'] for r in records]);labels=task['labels'][task['calibration']]
                    gain=source_yield_calibration(q[:nc],labels,metadata['floor']) if dataset=='cellbench' else logratio_source_yields(q[:nc],labels,task['groups'][task['calibration']],metadata['floor'])
                    pred=rna_fractions_from_read_weights(q[nc:],gain['relative_source_yields'])
                mse=fraction_mse(pred,task['labels'][task['evaluation']],task['groups'][task['evaluation']]) if pred is not None else None
                folds.append({'dataset':dataset,'fold':task['fold'],'method':method,'MSE':mse,'all_fits_certified':complete,'calibration_rows':nc,'query_rows':len(task['evaluation'])})
                calibrations.append({'fold':task['fold'],'method':method,'gain':gain,'calibration_ids':task['ids'][task['calibration']].tolist()})
                predictions.write(json.dumps({'fold':task['fold'],'method':method,'prediction':pred,'truth':task['labels'][task['evaluation']],
                    'sample_ids':task['ids'][task['evaluation']],'raw_RNA_shares':np.stack([r['weights'] for r in records[nc:]]) if all('weights' in r for r in records[nc:]) else None,
                    'converged':complete,'target':metadata['target']},default=serializable,allow_nan=False)+'\n');predictions.flush()
            write_json(output/'fold-progress.json',folds);write_json(output/'calibrations.json',calibrations)
            print(json.dumps({'native_fold_complete':dataset+'|'+task['fold'],'unique_cases':len(cache)}),flush=True)
    metrics=[]
    for method in methods:
        selected=[r for r in folds if r['method']==method];complete=all(r['all_fits_certified'] and r['MSE'] is not None for r in selected)
        metrics.append({'method':method,'folds':len(selected),'certified_folds':sum(r['all_fits_certified'] for r in selected),
            'RMSE_all_folds':float(np.sqrt(np.mean([r['MSE'] for r in selected]))) if complete else None})
    old=next(r['RMSE_all_folds'] for r in metrics if r['method']=='pooled_squarem')
    summary={'dataset':dataset,'metrics':metrics,'fold_metrics':folds,'unique_count_cases':len(cache),'unique_geometries':len(geometries),
        'fit_attempts':calls,'distinct_fit_seconds':seconds,'seconds':perf_counter()-started,'pooled_baseline_replay_passed':old is not None and abs(old-plan['native_datasets'][dataset]['original_pooled_RMSE'])<=plan['native_parent_RMSE_tolerance'],
        'independent_relaxation_checks':len(nesting),'all_independent_relaxation_checks':all(nesting),'unchanged_original_roles_and_calibration_budget':True,'no_new_benchmark':True,
        'technical_repeat_alignment_is_an_assumption':True,'novel_algorithm_claim':False,'new_methods_joint_global_certificate':False}
    write_json(output/'summary.json',summary)
    if not summary['pooled_baseline_replay_passed'] or not all(nesting):raise RuntimeError('Pooled or relaxation replay failed; outputs retained')
    return summary
