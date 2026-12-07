"""Tighten a valid dual bound at frozen fit points, without optimization."""
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import block_diag
from .native import source_profiles
from emfm.data.independent_task import logratio_source_yields
from emfm.models.deconvolution_baselines import source_yield_calibration,fraction_mse
from emfm.models.count_mixture import rna_fractions_from_read_weights
from emfm.evaluation.program_screen.evaluate import serializable,write_json


def sharp_coordinate_bound(blocks):
    audits=[]
    for q in blocks:
        q=np.asarray(q,float)
        if q.ndim!=2 or min(q.shape)<1 or not np.isfinite(q).all():raise ValueError('Finite nonempty basis blocks required')
        rows,columns=q.shape;eps=np.finfo(float).eps;t=2*rows*eps
        if t>=.01:raise ValueError('Basis too large for audited dot-product roundoff bound')
        gram=q.T@q;gamma=t/(1-t)
        entry_error=gamma*float(np.max(np.diag(gram)))/(1-gamma)
        gersh=float(np.min(np.diag(gram)-(np.abs(gram).sum(axis=1)-np.abs(np.diag(gram)))))
        arithmetic=16*eps*columns**2*max(1.,float(np.max(np.abs(gram))))
        lower=gersh-columns*entry_error-arithmetic
        if not np.isfinite(lower) or lower<=0:raise ValueError('Positive audited Gram eigenvalue lower bound required')
        audits.append({'rows':rows,'columns':columns,'gershgorin_lower_bound':gersh,'dot_entry_error_bound':entry_error,
            'arithmetic_margin':arithmetic,'gram_eigenvalue_lower_bound':lower})
    if not audits:raise ValueError('At least one type basis required')
    lower=min(a['gram_eigenvalue_lower_bound'] for a in audits)
    return {'coefficient_norm_bound':float(1/np.sqrt(lower)),'gram_eigenvalue_lower_bound':lower,'blocks':audits,
        'proof':'nonnegative type contributions have total L1 mass one; coordinate squared norm <= contribution squared norm / Gram eigenvalue lower bound'}


def recertify_point(counts,design,slices,fit,*,tolerance=1e-6):
    y=np.asarray(counts,float);a=np.asarray(design,float);slices=np.asarray(slices,int);b=np.asarray(fit['span_coordinates'],float)
    if y.ndim!=1 or a.ndim!=2 or len(a)!=len(y) or b.shape!=(a.shape[1],) or not np.isfinite(y).all() or np.any(y<0) or y.sum()<=0:raise ValueError('Original aligned counts/basis/coordinates required')
    if slices.ndim!=2 or slices.shape[1]!=2 or slices[0,0]!=0 or slices[-1,1]!=len(b) or np.any(slices[:,1]<=slices[:,0]) or not np.array_equal(slices[1:,0],slices[:-1,1]):raise ValueError('Complete contiguous type basis slices required')
    blocks=[a[:,start:end] for start,end in slices];constraint=block_diag(*blocks);eta=(constraint@b).reshape(len(blocks),len(y));p=eta.sum(axis=0)
    if np.min(eta)<0 or abs(eta.sum()-1)>1e-10 or np.any(p[y>0]<=0):raise ValueError('Original physical fit must replay without parameter repair')
    weights=eta.sum(axis=1);q=y/y.sum();positive=y>0;score=-float(q[positive]@np.log(p[positive]));ratio=np.zeros(len(y));ratio[positive]=q[positive]/p[positive]
    gradient=-a.T@ratio;mass=np.concatenate([v.sum(axis=0) for v in blocks])
    if not np.allclose(weights,fit['weights'],rtol=0,atol=1e-10) or abs(score-fit['negative_log_score_per_read'])>1e-10:raise ValueError('Original prediction/likelihood must replay')
    certificate=fit['final_linear_certificate'];sparse=certificate['dual_cone_multipliers_sparse'];index=np.asarray(sparse['indices'],int);values=np.asarray(sparse['values'],float)
    if sparse['length']!=eta.size or len(index)!=len(values) or len(set(index.tolist()))!=len(index) or np.any(index<0) or np.any(index>=eta.size) or np.any(values<0) or not np.isfinite(values).all():raise ValueError('Exact nonnegative sparse dual required')
    dual=np.zeros(eta.size);dual[index]=values;nu=certificate['dual_mass_multiplier'];residual=float(np.linalg.norm(gradient-(constraint.T@dual+mass*nu)))
    if not np.isfinite(residual) or abs(residual-certificate['dual_residual_norm'])>1e-9:raise ValueError('Original proper-gradient dual residual must replay')
    bound=sharp_coordinate_bound(blocks);new_gap=max(0.,float(gradient@b-nu+bound['coefficient_norm_bound']*residual))
    _,s,v=np.linalg.svd(a,full_matrices=len(a)<a.shape[1]);rank=int(np.sum(s>s[0]*fit['identification']['identification_tolerance']))
    readout=np.zeros((len(blocks),len(b)))
    for k,(start,end) in enumerate(slices):readout[k,start:end]=blocks[k].sum(axis=0)
    effect=float(np.linalg.norm(readout@v[rank:].T,ord=2)) if rank<len(b) else 0.;identified=effect<=1e-8
    if identified!=fit['identification']['type_identified']:raise ValueError('Original type identification must replay')
    passed=bool(new_gap<=tolerance and identified)
    return {'converged':passed,'status':'frozen_point_sharp_bound_passed' if passed else 'frozen_point_still_uncertified','weights':np.asarray(fit['weights']),
        'legacy_converged':fit['converged'],'legacy_status':fit['status'],'legacy_gap':fit['global_objective_error_upper_bound_per_read'],
        'sharp_gap':new_gap,'dual_residual_norm':residual,'bound':bound,'proper_objective':score,'objective_lower_bound':score-new_gap,
        'prediction_replay_max_error':float(np.max(np.abs(weights-fit['weights']))),'likelihood_replay_error':abs(score-fit['negative_log_score_per_read']),
        'type_identified':identified,'parameters_changed':False,'new_fits':0,'tolerance':tolerance}


def replay_native_certificates(tasks,dataset,metadata,reference_groups,parent,output,*,tolerance=1e-6):
    started=perf_counter();parent=Path(parent);output=Path(output);methods=['pooled_squarem','template_strict','affine_cone']
    audits=json.loads((parent/'reference-audits.json').read_text());summary=json.loads((parent/'summary.json').read_text())
    with np.load(parent/'reference-geometries.npz',allow_pickle=False) as z:arrays={key:z[key] for key in z.files}
    geometries={(r['source'],hashlib.sha256(arrays[r['geometry']+'_reference'].tobytes()).hexdigest()):r['geometry'] for r in audits}
    with gzip.open(parent/'fit-traces.jsonl.gz','rt') as f:rows=[json.loads(line) for line in f]
    fits={}
    for row in rows:
        key=(row['geometry'],row['sample_id'],row['method'])
        if key in fits:raise ValueError('Duplicate frozen fit identity')
        fits[key]=row['fit']
    with gzip.open(parent/'predictions.jsonl.gz','rt') as f:old_predictions={(r['fold'],r['method']):r for r in map(json.loads,f)}
    cache={};metrics=[];replays=[]
    with gzip.open(output/'recertificates.jsonl.gz','xt',encoding='utf-8') as trace,gzip.open(output/'predictions.jsonl.gz','xt',encoding='utf-8') as predictions:
        for task in tasks:
            r,_,_,_=source_profiles(task,reference_groups[task['source']],metadata['pseudocount']);geometry=geometries[task['source'],hashlib.sha256(r.tobytes()).hexdigest()]
            all_rows=np.r_[task['calibration'],task['evaluation']];nc=len(task['calibration']);data={m:[] for m in methods}
            for index in all_rows:
                sample=str(task['ids'][index]);y=task['counts'][index].toarray().ravel()
                for method in methods:
                    key=(geometry,sample,method);fit=fits[key]
                    if method=='affine_cone':
                        if key not in cache:
                            try:answer=recertify_point(y,arrays[geometry+'_design'],arrays[geometry+'_type_slices'],fit,tolerance=tolerance)
                            except (ValueError,FloatingPointError,KeyError,np.linalg.LinAlgError) as exc:answer={'converged':False,'status':'replay_exception','error':str(exc),'weights':fit.get('weights'),'parameters_changed':False,'new_fits':0}
                            cache[key]=answer;trace.write(json.dumps({'geometry':geometry,'sample_id':sample,**answer},default=serializable,allow_nan=False)+'\n');trace.flush()
                        data[method].append(cache[key])
                    else:data[method].append(fit)
            for method,items in data.items():
                complete=all(v['converged'] for v in items);prediction=None
                if complete:
                    q=np.stack([v['weights'] for v in items]);labels=task['labels'][task['calibration']]
                    gain=source_yield_calibration(q[:nc],labels,metadata['floor']) if dataset=='cellbench' else logratio_source_yields(q[:nc],labels,task['groups'][task['calibration']],metadata['floor'])
                    prediction=rna_fractions_from_read_weights(q[nc:],gain['relative_source_yields'])
                mse=fraction_mse(prediction,task['labels'][task['evaluation']],task['groups'][task['evaluation']]) if prediction is not None else None
                old=old_predictions[task['fold'],method]
                if old['converged']:replays.append(prediction is not None and np.allclose(prediction,old['prediction'],rtol=0,atol=1e-10))
                metrics.append({'fold':task['fold'],'method':method,'converged':complete,'MSE':mse})
                predictions.write(json.dumps({'fold':task['fold'],'method':method,'converged':complete,'prediction':prediction,'truth':task['labels'][task['evaluation']],'sample_ids':task['ids'][task['evaluation']]},default=serializable,allow_nan=False)+'\n')
    result=[]
    for method in methods:
        selected=[v for v in metrics if v['method']==method];complete=len(selected)==len(tasks) and all(v['converged'] for v in selected)
        result.append({'method':method,'certified_folds':sum(v['converged'] for v in selected),'folds':len(tasks),'RMSE_all_folds':float(np.sqrt(np.mean([v['MSE'] for v in selected]))) if complete else None})
    final={'dataset':dataset,'new_fits':0,'parameters_changed':False,'point_recertifications':len(cache),'certified_points':sum(v['converged'] for v in cache.values()),
        'recertification_failures':[{'geometry':k[0],'sample_id':k[1],'status':v['status'],'error':v.get('error'),'sharp_gap':v.get('sharp_gap')} for k,v in cache.items() if not v['converged']],
        'metrics':result,'fold_metrics':metrics,'all_prior_available_predictions_replay':all(replays),'prior_prediction_replays':len(replays),
        'inherited_fit_seconds':summary['distinct_fit_seconds'],'seconds':perf_counter()-started,'tolerance_unchanged':tolerance,'legacy_certificate_mode_preserved':True}
    write_json(output/'summary.json',final)
    if not all(replays):raise RuntimeError('Frozen old predictions changed; outputs retained')
    return final
