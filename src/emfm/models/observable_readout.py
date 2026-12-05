"""Standard training-only heads for independently bounded assay observables."""
from collections import Counter
from time import perf_counter

import numpy as np

from .deconvolution_baselines import fit_ridge_path,fit_rbf_path,_rbf_matrix


def predict_observables(features, model):
    x=np.asarray(features,dtype=float)
    if x.ndim!=2 or x.shape[1]!=len(model['feature_mean']) or not np.isfinite(x).all():
        raise ValueError('Aligned finite observable feature rows required')
    z=(x-model['feature_mean'])/model['feature_scale']
    if 'bandwidth' in model:
        kernel=_rbf_matrix(z,model['training_features_standardized'],model['bandwidth'])
        z=kernel-kernel.mean(axis=1)[:,None]-model['kernel_column_mean'][None,:]+model['kernel_grand_mean']
    result=z@model['coefficients']+model['target_mean']
    if not np.isfinite(result).all():raise ValueError('Finite raw predictions required before independent clipping')
    return np.clip(result,0,1)


def _rows(values, n):
    rows=np.asarray(values)
    if (rows.ndim!=1 or not len(rows) or not np.issubdtype(rows.dtype,np.integer)
            or len(set(rows.tolist()))!=len(rows) or np.any(rows<0) or np.any(rows>=n)):
        raise ValueError('Nonempty unique integer source rows required')
    return rows


def fit_observable_views(views, labels, inner_splits, final, query, alphas, bandwidths):
    """Pool inner held-out subject MSE; return every view and training-selected view."""
    y=np.asarray(labels,dtype=float)
    if y.ndim!=2 or not y.shape[1] or not views or not inner_splits or 'inner-selected' in views:
        raise ValueError('Independent target columns, feature views and inner folds required')
    final=_rows(final,len(y));query=_rows(query,len(y))
    if set(final)&set(query) or not np.isfinite(y[final]).all() or np.any((y[final]<0)|(y[final]>1)):
        raise ValueError('Disjoint query and complete independently bounded training targets required')
    splits=[(_rows(train,len(y)),_rows(validation,len(y))) for train,validation in inner_splits]
    seen=[]
    for train,validation in splits:
        if len(train)<2 or set(train)&set(validation) or set(train)|set(validation)!=set(final):
            raise ValueError('Each inner fold must partition the exact permitted training subjects')
        seen.extend(validation.tolist())
    if Counter(seen)!=Counter(final.tolist()):
        raise ValueError('Each permitted subject must appear in exactly one inner validation fold')
    predictions={};models={};selections={};seconds={}
    for name,values in views.items():
        started=perf_counter();x=np.asarray(values,dtype=float)
        if x.ndim!=2 or x.shape[0]!=len(y) or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError('Complete finite clinical feature rows required')
        scores={}
        for train,validation in splits:
            candidates=[('linear',m) for m in fit_ridge_path(x[train],y[train],alphas,scale_floor=1e-8)]
            candidates += [('rbf',m) for m in fit_rbf_path(x[train],y[train],alphas,bandwidths,scale_floor=1e-8)]
            for kernel,model in candidates:
                key=(kernel,model['alpha'],model.get('bandwidth'))
                squared=float(np.sum((predict_observables(x[validation],model)-y[validation])**2))
                scores[key]=scores.get(key,0.0)+squared
        choices=[{'kernel':k[0],'alpha':k[1],'bandwidth':k[2],
                  'validation_mse':v/(len(final)*y.shape[1]),'inner_validation_subjects':len(final)} for k,v in scores.items()]
        chosen=min(choices,key=lambda row:row['validation_mse'])
        model=(fit_ridge_path(x[final],y[final],[chosen['alpha']],scale_floor=1e-8)[0] if chosen['kernel']=='linear'
               else fit_rbf_path(x[final],y[final],[chosen['alpha']],[chosen['bandwidth']],scale_floor=1e-8)[0])
        predictions[name]=predict_observables(x[query],model);models[name]=model
        selections[name]={'selected':chosen,'choices':choices};seconds[name]=perf_counter()-started
    selected=min(views,key=lambda name:selections[name]['selected']['validation_mse'])
    predictions['inner-selected']=predictions[selected]
    selections['inner-selected']={'selected_feature_space':selected,'selected':selections[selected]['selected']}
    seconds['inner-selected']=sum(seconds.values())
    return predictions,models,selections,seconds
