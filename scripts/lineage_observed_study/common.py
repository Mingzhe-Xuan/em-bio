"""Observed-only global-barcode roles, weighted masks, and predictive metrics."""
from pathlib import Path
import numpy as np


def load_role(path,role,plan):
    if role not in ('train','validation','test'):raise ValueError('Explicit global-barcode role required')
    minimum=plan['model_settings']['minimum_early_count'];probabilities=plan['keep_probabilities']
    with np.load(Path(path),allow_pickle=False) as data:
        X,Y,F,M=[np.asarray(data[key]).copy() for key in
            ('base_observed_early','observed_late','global_clone_fold','masked_observed_early')]
    if X.ndim!=1 or X.shape!=Y.shape or X.shape!=F.shape or M.shape!=(plan['mask_replicates'],len(probabilities),len(X)):
        raise ValueError('Exact global barcode count/fold/mask dimensions required')
    if any(not np.isfinite(v).all() or np.any(v!=np.floor(v)) or np.any(v<0) for v in (X,Y,F,M)) or np.any(F>2):
        raise ValueError('Finite nonnegative observed integer arrays and folds0..2 required')
    if probabilities[0]!=1 or np.any(M>X) or not np.all(M[:,0]==X):raise ValueError('Saved nested cell-mask count contract violated')
    if np.any(np.diff(M,axis=1)>0):raise ValueError('Retained counts must be nested in protocol order')
    fold=('train','validation','test').index(role);source=(F==fold)&(X>=minimum)
    groups=[]
    for j,keep in enumerate(probabilities):
        for replicate in range(1 if keep==1 else plan['mask_replicates']):
            early=M[replicate,j];eligible=(F==fold)&(early>=minimum)
            groups.append({'keep_probability':keep,'replicate':replicate,'clone_columns':np.flatnonzero(eligible),
                'early':early[eligible],'late':Y[eligible]})
    return {'role':role,'source_early':X[source],'source_late':Y[source],
        'source_clone_columns':np.flatnonzero(source),'groups':groups}


def augmentation(training,plan):
    if training['role']!='train':raise ValueError('Augmentation accepts training barcodes only')
    X=[];Y=[];S=[];W=[];levels=plan['keep_probabilities'];groups=training['groups']
    for group in groups:
        n=len(group['early'])
        if not n:raise ValueError('Every predeclared training mask cohort required')
        keep=group['keep_probability'];replicates=1 if keep==1 else plan['mask_replicates']
        X.extend(group['early']);Y.extend(group['late']);S.extend([keep]*n);W.extend([1/(len(levels)*replicates*n)]*n)
    X,Y,S,W=np.asarray(X),np.asarray(Y),np.asarray(S),np.asarray(W)
    info={'original_augmented_rows':len(X),'source_training_barcode_rows':len(training['source_early']),
        'retention_weight_totals':{str(s):float(W[S==s].sum()) for s in levels},'biological_replicates_from_masks':False}
    if plan['collapse_regression_patterns']:
        values,inverse=np.unique(np.column_stack((X,Y,S)),axis=0,return_inverse=True)
        W=np.bincount(inverse,weights=W);X,Y=values[:,:2].astype(np.int64).T;S=values[:,2]
    info['weighted_patterns']=len(X)
    if not np.isclose(W.sum(),1.,rtol=0,atol=1e-12):raise ValueError('Normalized augmentation objective required')
    return (X,Y,S,W),info


def predictive_metrics(prediction,late):
    Y=np.asarray(late);lp=np.asarray(prediction['log_probability']);p0=np.asarray(prediction['late_zero_probability']);mean=np.asarray(prediction['mean'])
    if not len(Y):return {'status':'empty_eligible_cohort','n':0,'nll':None}
    if any(v.shape!=Y.shape or not np.isfinite(v).all() for v in (lp,p0,mean)) or np.any(lp>1e-10) or np.any((p0<0)|(p0>1)) or np.any(mean<0):
        return {'status':'invalid_predictive_distribution','n':len(Y),'nll':None}
    return {'status':'ok_prediction','n':len(Y),'late_zero':int(np.count_nonzero(Y==0)),
        'nll':float(-lp.mean()),'zero_brier':float(np.mean((p0-(Y==0))**2)),
        'mean_absolute_error':float(np.mean(np.abs(mean-Y))),
        'predicted_zero_mean':float(p0.mean()),'observed_zero_fraction':float(np.mean(Y==0))}


def macro_validation(rows,plan):
    if not rows or any(row['role']!='validation' for row in rows):raise ValueError('Model selection accepts validation predictions only')
    values=[]
    for keep in plan['keep_probabilities']:
        group=[row for row in rows if row['keep_probability']==keep]
        expected=1 if keep==1 else plan['mask_replicates']
        if len(group)!=expected or any(not row['fit_valid'] or row['status']!='ok_prediction' for row in group):return None
        values.append(float(np.mean([row['nll'] for row in group])))
    return float(np.mean(values))


def select_components(candidates):
    valid=[row for row in candidates if row['validation_macro_nll'] is not None and row['fit_valid']]
    return min(valid,key=lambda row:(row['validation_macro_nll'],row['components']))['components'] if valid else None
