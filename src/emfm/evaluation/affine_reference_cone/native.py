"""Original CellBench/GSE folds, technical references, unchanged calibration budgets."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.models.affine_reference_cone import AffineReferenceCone,fit_affine_cone
from emfm.models.count_mixture import fit_count_mixture,rna_fractions_from_read_weights
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.models.deconvolution_baselines import source_yield_calibration,fraction_mse
from emfm.data.independent_task import logratio_source_yields


def source_profiles(task,reference_groups,pseudocount):
    x=task['counts'];rows=np.asarray(task['reference']);pure=np.asarray(task['pure']);groups=np.asarray(reference_groups)
    if (len(groups)!=x.shape[0] or len(set(rows))!=len(rows) or set(rows)&(set(task['calibration'])|set(task['evaluation']))
        or np.any(pure[rows]<0) or pseudocount<=0):raise ValueError('Original disjoint pure reference rows/groups required')
    labels=sorted(set(groups[rows].tolist()));types=task['labels'].shape[1];columns=[];masses=[];audit=[];type_groups=[]
    for k in range(types):
        rr=[];totals=[]
        present=[group for group in labels if np.any((pure[rows]==k)&(groups[rows]==group))]
        if not present:raise ValueError('Every type needs actual permitted reference libraries')
        type_groups.append(present)
        for group in present:
            selected=rows[(pure[rows]==k)&(groups[rows]==group)]
            counts=np.asarray(x[selected].sum(axis=0)).ravel()+pseudocount/len(present);total=float(counts.sum())
            rr.append(counts/total);totals.append(total);audit.append({'type':k,'group':group,'source_ids':task['ids'][selected].tolist(),'pseudocount_per_gene':pseudocount/len(present)})
        columns.append(np.column_stack(rr));masses.append(np.asarray(totals)/sum(totals))
    width=max(c.shape[1] for c in columns);padding=[]
    for k in range(types):
        extra=width-columns[k].shape[1];padding.append(extra)
        if extra:
            columns[k]=np.column_stack([columns[k],np.repeat(columns[k][:,:1],extra,axis=1)])
            masses[k]=np.r_[masses[k],np.zeros(extra)]
    reference=np.stack(columns,axis=1);pooling=np.stack(masses)
    pooled=np.einsum('gkd,kd->gk',reference,pooling)
    old=[]
    for k in range(types):
        counts=np.asarray(x[rows[pure[rows]==k]].sum(axis=0)).ravel()+pseudocount;old.append(counts/counts.sum())
    error=float(np.max(np.abs(pooled-np.column_stack(old))))
    if error>1e-12:raise ValueError('Original pooled reference must be exactly nested with unchanged total smoothing')
    return reference,pooled,pooling,{'groups':labels,'actual_groups_by_type':type_groups,'source_libraries':audit,
        'exact_duplicate_padding_by_type':padding,'padding_adds_no_profile_span_or_source_libraries':True,
        'pooled_reference_replay_max_error':error,'replicates_are_not_biological_donors':True}


def _compact_fit(fit):
    record={k:v for k,v in fit.items() if k!='type_contributions'}
    if 'type_contributions' in fit:record['type_contributions_stored_as']='exact saved design/type slices multiplied by span_coordinates'
    cert=record.get('final_linear_certificate')
    if cert and 'dual_nonnegative_cone_multipliers' in cert:
        cert=dict(cert);value=cert.pop('dual_nonnegative_cone_multipliers');index=np.flatnonzero(value!=0)
        cert['dual_cone_multipliers_sparse']={'length':len(value),'indices':index,'values':value[index]};record['final_linear_certificate']=cert
    return record


def run_native_cone(tasks,dataset,metadata,plan,output,*,reference_groups):
    started=perf_counter();output=Path(output);expected=plan['native_datasets'][dataset]['folds'];methods=plan['native_methods']
    if len(tasks)!=expected or len({t['fold'] for t in tasks})!=expected:raise ValueError('All original unique native folds required')
    if any((output/p).exists() for p in ['fit-traces.jsonl.gz','predictions.jsonl.gz']):raise FileExistsError('Fresh native cone output required')
    cache={};geometries={};arrays={};audits=[];fold_metrics=[];calibrations=[];geometry_seconds=0.;distinct_seconds={m:0. for m in methods};fits={m:0 for m in methods}
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace,gzip.open(output/'predictions.jsonl.gz','xt',encoding='utf-8') as predictions:
        for task in tasks:
            before=perf_counter();r,pooled,pooling,audit=source_profiles(task,reference_groups[task['source']],metadata['pseudocount'])
            profile_key=task['source']+'|'+hashlib.sha256(r.tobytes()).hexdigest()
            rows=np.concatenate([task['calibration'],task['evaluation']]);nc=len(task['calibration']);keys=[]
            if profile_key not in geometries:
                first=task['counts'][rows[0]].toarray().ravel();geometry=AffineReferenceCone(first,r,allow_fractional_counts=True,**plan['model_settings'])
                name='geometry'+str(len(geometries));geometries[profile_key]=(geometry,name)
                arrays[name+'_reference']=r;arrays[name+'_design']=geometry.design;arrays[name+'_type_slices']=np.asarray([[sl.start,sl.stop] for sl in geometry.slices]);arrays[name+'_pooled']=pooled;arrays[name+'_pooling_weights']=pooling
                audits.append({'geometry':name,'source':task['source'],'first_fold':task['fold'],**audit,'identification':geometry.identification})
                np.savez_compressed(output/'reference-geometries.npz',**arrays);write_json(output/'reference-audits.json',audits)
            geometry,name=geometries[profile_key];geometry_seconds+=perf_counter()-before
            for row in rows:
                y=task['counts'][row].toarray().ravel();key=(profile_key,str(task['ids'][row]),hashlib.sha256(y.tobytes()).hexdigest());keys.append(key)
                if key in cache:continue
                answers={};before=perf_counter()
                try:
                    raw=fit_count_mixture(y,pooled,solver='squarem',max_iter=metadata['count_settings']['max_iter'],tol=metadata['count_settings']['tolerance']);raw['status']='original_pooled_count';raw['negative_log_score_per_read']=raw['objective_history_per_read'][-1]
                except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as exc:raw={'converged':False,'status':'fit_exception','error':str(exc)}
                answers['pooled_squarem']=(raw,perf_counter()-before);before=perf_counter()
                try:multi=fit_strict_free(TemplateGeneContext(y,r,np.empty((len(y),0))),settings=ProgramFitSettings(**plan['fit_settings']))
                except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as exc:multi={'converged':False,'status':'fit_exception','error':str(exc)}
                answers['template_strict']=(multi,perf_counter()-before);before=perf_counter()
                try:
                    if not multi['converged']:raise RuntimeError('Strict multireference seed unavailable; failure retained')
                    prepared=geometry.with_counts(y,allow_fractional_counts=True)
                    cone=fit_affine_cone(prepared,initial_joint_weights=np.asarray(multi['joint_weights']),**plan['cone_fit_settings'])
                    if cone.get('likelihood_certified') and cone['negative_log_score_per_read']>multi['negative_log_score_per_read']+1e-10:cone={**cone,'converged':False,'status':'nested_likelihood_replay_failed'}
                except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as exc:cone={'converged':False,'status':'fit_exception','error':str(exc)}
                answers['affine_cone']=(cone,perf_counter()-before);cache[key]=answers
                for method,(fit,elapsed) in answers.items():
                    distinct_seconds[method]+=elapsed;fits[method]+=1
                    trace.write(json.dumps({'geometry':name,'sample_id':str(task['ids'][row]),'method':method,'fit':_compact_fit(fit),'attempt_wall_seconds':elapsed},default=serializable,allow_nan=False)+'\n')
                trace.flush()
                if len(cache)%20==0:
                    write_json(output/'fit-progress.json',{'unique_count_cases':len(cache),'fit_attempts':fits,'distinct_fit_seconds':distinct_seconds,'last_cone_status':cone['status']})
                    print(json.dumps({'native_cases_complete':len(cache),'last_cone_status':cone['status']}),flush=True)
            for method in methods:
                records=[cache[key][method][0] for key in keys];complete=all(r['converged'] for r in records);gain=None;pred=None
                if complete:
                    q=np.stack([r['weights'] for r in records]);labels=task['labels'][task['calibration']]
                    gain=(source_yield_calibration(q[:nc],labels,metadata['floor']) if dataset=='cellbench' else logratio_source_yields(q[:nc],labels,task['groups'][task['calibration']],metadata['floor']))
                    pred=rna_fractions_from_read_weights(q[nc:],gain['relative_source_yields'])
                mse=fraction_mse(pred,task['labels'][task['evaluation']],task['groups'][task['evaluation']]) if pred is not None else None
                fold_metrics.append({'dataset':dataset,'fold':task['fold'],'method':method,'MSE':mse,'all_fits_certified':complete,'calibration_rows':nc,'query_rows':len(task['evaluation'])})
                calibrations.append({'fold':task['fold'],'method':method,'gain':gain,'calibration_ids':task['ids'][task['calibration']].tolist()})
                predictions.write(json.dumps({'fold':task['fold'],'method':method,'prediction':pred,'truth':task['labels'][task['evaluation']],
                    'sample_ids':task['ids'][task['evaluation']],'raw_RNA_shares':np.stack([r['weights'] for r in records[nc:]]) if all('weights' in r for r in records[nc:]) else None,
                    'converged':complete,'target':metadata['target']},default=serializable,allow_nan=False)+'\n');predictions.flush()
            print(json.dumps({'native_fold_complete':dataset+'|'+task['fold'],'unique_cases':len(cache),'cone_certified_so_far':sum(v['affine_cone'][0]['converged'] for v in cache.values())}),flush=True)
            write_json(output/'fold-progress.json',fold_metrics);write_json(output/'calibrations.json',calibrations)
    metrics=[]
    for method in methods:
        selected=[r for r in fold_metrics if r['method']==method];complete=all(r['all_fits_certified'] and r['MSE'] is not None for r in selected)
        metrics.append({'method':method,'folds':len(selected),'certified_folds':sum(r['all_fits_certified'] for r in selected),
            'RMSE_all_folds':float(np.sqrt(np.mean([r['MSE'] for r in selected]))) if complete else None})
    replay=next(r['RMSE_all_folds'] for r in metrics if r['method']=='pooled_squarem');old=plan['native_datasets'][dataset]['original_pooled_RMSE']
    if replay is None or abs(replay-old)>plan['native_parent_RMSE_tolerance']:raise RuntimeError('Original native pooled baseline replay failed; outputs retained')
    lookup={r['method']:r for r in metrics};primary=lookup['affine_cone']['RMSE_all_folds']
    summary={'dataset':dataset,'target':metadata['target'],'metrics':metrics,'fold_metrics':fold_metrics,'unique_count_cases':len(cache),'unique_geometries':len(geometries),
        'fit_attempts':fits,'distinct_fit_seconds':distinct_seconds,'geometry_seconds':geometry_seconds,'seconds':perf_counter()-started,'pooled_baseline_replay_passed':True,
        'better_than_controls':{m:bool(primary is not None and lookup[m]['RMSE_all_folds'] is not None and primary<lookup[m]['RMSE_all_folds']) for m in methods if m!='affine_cone'},
        'unchanged_original_roles_and_calibration_budget':True,'no_new_benchmark':True,'technical_reference_repeats_are_not_biological_donors':True,'novel_algorithm_claim':False}
    np.savez_compressed(output/'reference-geometries.npz',**arrays);write_json(output/'reference-audits.json',audits);write_json(output/'calibrations.json',calibrations);write_json(output/'summary.json',summary)
    return summary
