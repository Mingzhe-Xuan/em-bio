"""Subject bootstrap retaining original folds and refitting each trained readout."""
import numpy as np
from scipy import stats


def weighted_oof_flow(features,observed,folds,weights,*,ridge=.1):
    x=np.asarray(features,float);y=np.asarray(observed,float);f=np.asarray(folds);w=np.asarray(weights,float)
    if (x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or f.shape!=(len(x),) or w.shape!=(len(x),)
            or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(w).all()
            or np.any(w<0) or w.sum()<=0 or len(set(f))<2):
        raise ValueError('Finite subject-aligned arrays and nonnegative bootstrap multiplicities required')
    pred=np.empty_like(y);mean_pred=np.empty_like(y)
    for fold in sorted(set(f)):
        train=f!=fold;query=~train;weight=w[train]
        if weight.sum()<=0:raise ValueError('Every bootstrap fold needs positive training support')
        mean=np.average(x[train],axis=0,weights=weight)
        scale=np.maximum(np.sqrt(np.average((x[train]-mean)**2,axis=0,weights=weight)),1e-8)
        a=(x[train]-mean)/scale;b=(x[query]-mean)/scale
        target_mean=np.average(y[train],axis=0,weights=weight)
        coef=np.linalg.solve(a.T@(weight[:,None]*a)+ridge*np.eye(x.shape[1]),a.T@(weight[:,None]*(y[train]-target_mean)))
        pred[query]=np.clip(target_mean+b@coef,0,1);mean_pred[query]=target_mean
    return pred,mean_pred


def refit_paired_bootstrap(features,observed,folds,*,resamples=2000,seed=20261211):
    if 'GPGA' not in features:raise ValueError('Prespecified GPGA method required')
    y=np.asarray(observed,float);rng=np.random.default_rng(seed);methods=[m for m in features if m!='GPGA']+['training-mean']
    differences={m:[] for m in methods};point={}
    original={}
    for method,q in features.items():original[method],mean=weighted_oof_flow(q,y,folds,np.ones(len(y)))
    original['training-mean']=mean
    for m in methods:point[m]=float(np.mean((original['GPGA']-y)**2-(original[m]-y)**2))
    for _ in range(resamples):
        w=rng.multinomial(len(y),np.full(len(y),1/len(y)))
        predictions={}
        for method,q in features.items():predictions[method],mean=weighted_oof_flow(q,y,folds,w)
        predictions['training-mean']=mean
        for method in methods:
            delta=np.mean((predictions['GPGA']-y)**2-(predictions[method]-y)**2,axis=1)
            differences[method].append(float(np.average(delta,weights=w)))
    return [{'control':m,'MSE_difference_first_minus_second':point[m],
             'interval':np.quantile(differences[m],[.025,.975]).tolist(),'resamples':resamples,
             'unit':'independent original subject, all copies retain original outer fold',
             'readout_refitted_each_resample':True,'reference_only_GPGA_features_fixed':True} for m in methods]


def paired_spearman_difference(first,second,outcome,*,resamples=2000,seed=20261211):
    a=np.asarray(first,float);b=np.asarray(second,float);y=np.asarray(outcome,float)
    if a.ndim!=1 or a.shape!=b.shape or a.shape!=y.shape or not np.isfinite([a,b,y]).all():
        raise ValueError('Common independent complete-case subjects required')
    ix=np.random.default_rng(seed).integers(0,len(y),size=(resamples,len(y)))
    def row_corr(x,z):
        x=stats.rankdata(x,axis=1);z=stats.rankdata(z,axis=1)
        x=x-x.mean(axis=1,keepdims=True);z=z-z.mean(axis=1,keepdims=True)
        den=np.sqrt(np.sum(x*x,axis=1)*np.sum(z*z,axis=1))
        return np.divide(np.sum(x*z,axis=1),den,out=np.full(len(x),np.nan),where=den>0)
    delta=row_corr(a[ix],y[ix])-row_corr(b[ix],y[ix]);valid=np.isfinite(delta)
    return {'n':len(y),'rho_difference_GPGA_minus_control':float(stats.spearmanr(a,y).statistic-stats.spearmanr(b,y).statistic),
        'interval':np.quantile(delta[valid],[.025,.975]).tolist(),'resamples':resamples,
        'interpretation':'Negative favors a stronger negative biological association; does not measure cell-fraction accuracy'}
