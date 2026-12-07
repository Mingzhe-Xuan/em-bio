"""Original native folds, count-supported source gene programs only."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.evaluation.coherent_reference_cone.inputs import complete_group_profiles
from emfm.models.count_mixture import fit_count_mixture,rna_fractions_from_read_weights
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.models.deconvolution_baselines import source_yield_calibration,fraction_mse
from emfm.data.independent_task import logratio_source_yields
from emfm.evaluation.programwise_rna.fitting import compact_fit
from .fitting import fit_case as fit_program_case,prepare_count_programs,save_fit_arrays
from .inputs import native_source_counts,native_source_halves,source_reference
from .validation import validate_source_halves,validation_summary
from emfm.evaluation.source_unit_programs import native_evidence


def run_native_count_programs(tasks,dataset,metadata,plan,output,*,reference_groups):
    output=Path(output);started=perf_counter();methods=plan['native_methods'];expected=plan['native_datasets'][dataset]['folds']
    if len(tasks)!=expected or len({t['fold'] for t in tasks})!=expected:raise ValueError('Every original unique native fold required')
    cache={};geometries={};arrays={};audits=[];folds=[];calibrations=[];seconds={m:0. for m in methods};calls={m:0 for m in methods};preparation=0.;validations=[];validation_seconds=0.
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace,gzip.open(output/'predictions.jsonl.gz','xt',encoding='utf-8') as predictions,gzip.open(output/'source-validation.jsonl.gz','xt',encoding='utf-8') as validation_file:
        for task in tasks:
            before=perf_counter();r,base,pooling,common,audit=complete_group_profiles(task,reference_groups[task['source']],metadata['pseudocount'])
            key=task['source']+'|'+hashlib.sha256(r.tobytes()+base.tobytes()+common.tobytes()).hexdigest();rows=np.r_[task['calibration'],task['evaluation']];nc=len(task['calibration']);keys=[]
            if key not in geometries:
                name='geometry'+str(len(geometries));sizes=[len(g) for g in audit['actual_groups_by_type']]
                source,units=native_source_counts(task,audit);smoothing=[metadata['pseudocount']/n for n in sizes]
                reconstructed,_=source_reference(source,smoothing,group_names=audit['actual_groups_by_type'])
                if not np.allclose(reconstructed,r,atol=1e-14,rtol=0):raise ValueError('Actual source counts must replay original references')
                halves,split_audit=native_source_halves(task,units,identity=key,seed=plan['seed'])
                validation_started=perf_counter()
                half_evidence={side:native_evidence(task,units,plan,split_audit=split_audit,side=side) for side in ('A','B')} if plan.get('source_evidence_policy') and split_audit['eligible'] else None
                validation=validate_source_halves(halves,split_audit,plan,name,smoothing=smoothing,group_names=audit['actual_groups_by_type'],
                            evidence_weights_by_half=None if half_evidence is None else {s:v[0] for s,v in half_evidence.items()})
                if half_evidence is not None:validation['source_evidence_by_training_half']={s:v[1] for s,v in half_evidence.items()}
                validation_seconds+=perf_counter()-validation_started
                validations.append(validation);validation_file.write(json.dumps({'geometry':name,'source':task['source'],'validation':validation},default=serializable,allow_nan=False)+'\n');validation_file.flush()
                weights,evidence_audit=native_evidence(task,units,plan,allow_fractional_counts=dataset=='gse220605')
                parts,part_audit,count_fit=prepare_count_programs(r,source,plan,name,common_reference=common,allow_fractional_counts=dataset=='gse220605',evidence_weights=weights);geometries[key]=(name,parts)
                part_audit['source_evidence']=evidence_audit
                save_fit_arrays(arrays,name,r,parts,count_fit);arrays[name+'_baseline']=base;arrays[name+'_common_reference']=common;arrays[name+'_pooling']=pooling
                audits.append({'geometry':name,'source':task['source'],'first_fold':task['fold'],'reference':audit,'programs':part_audit})
                np.savez_compressed(output/'program-references.npz',**arrays);write_json(output/'program-audits.json',audits)
            name,parts=geometries[key];preparation+=perf_counter()-before
            for row in rows:
                y=task['counts'][row].toarray().ravel();casekey=(key,str(task['ids'][row]),hashlib.sha256(y.tobytes()).hexdigest());keys.append(casekey)
                if casekey in cache:continue
                answers={}
                for method in methods:
                    before=perf_counter()
                    try:
                        if method=='pooled_squarem':
                            fit=fit_count_mixture(y,base,solver='squarem',max_iter=metadata['count_settings']['max_iter'],tol=metadata['count_settings']['tolerance']);fit['status']='original_pooled_count';fit['negative_log_score_per_read']=fit['objective_history_per_read'][-1]
                        elif method=='template_strict':fit=fit_strict_free(TemplateGeneContext(y,r,np.empty((len(y),0))),settings=ProgramFitSettings(**plan['fit_settings']))
                        else:
                            raw=answers['template_strict'][0]
                            fit=fit_program_case(y,r,method,parts,plan,raw_joint=raw.get('joint_weights'),allow_fractional_counts=dataset=='gse220605')
                    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:fit={'converged':False,'status':'fit_exception','error':type(exc).__name__+': '+str(exc)}
                    fit=compact_fit(fit);elapsed=perf_counter()-before;answers[method]=(fit,elapsed);seconds[method]+=elapsed;calls[method]+=1
                    trace.write(json.dumps({'geometry':name,'sample_id':str(task['ids'][row]),'method':method,'fit':fit,'attempt_wall_seconds':elapsed},default=serializable,allow_nan=False)+'\n');trace.flush()
                cache[casekey]=answers
                if len(cache)%20==0:
                    write_json(output/'fit-progress.json',{'unique_cases':len(cache),'fit_calls':calls,'qualified':{m:sum(v[m][0]['converged'] for v in cache.values()) for m in methods}})
                    print(json.dumps({'native_cases_complete':len(cache),'dataset':dataset}),flush=True)
            for method in methods:
                records=[cache[k][method][0] for k in keys];complete=all(r['converged'] for r in records);gain=None;pred=None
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
        metrics.append({'method':method,'folds':len(selected),'certified_folds':sum(r['all_fits_certified'] for r in selected),'RMSE_all_folds':float(np.sqrt(np.mean([r['MSE'] for r in selected]))) if complete else None})
    raw=next(v['RMSE_all_folds'] for v in metrics if v['method']=='pooled_squarem')
    summary={'dataset':dataset,'metrics':metrics,'fold_metrics':folds,'unique_count_cases':len(cache),'unique_geometries':len(geometries),'fit_attempts':calls,
        'distinct_fit_seconds':seconds,'preparation_seconds':preparation,'independent_validation_seconds':validation_seconds,'preparation_seconds_includes_validation':True,
        'source_validation':validation_summary(validations),'seconds':perf_counter()-started,'pooled_baseline_replay_passed':raw is not None and abs(raw-plan['native_datasets'][dataset]['original_pooled_RMSE'])<=plan['native_parent_RMSE_tolerance'],
        'unchanged_original_roles_and_calibration_budget':True,'no_new_benchmark':True,'novel_algorithm_claim':False}
    write_json(output/'summary.json',summary)
    if not summary['pooled_baseline_replay_passed']:raise RuntimeError('Original pooled replay failed; all attempts retained')
    return summary
