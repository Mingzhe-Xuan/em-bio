"""Donor-level application effects with explicit paired uncertainty."""
import numpy as np
from scipy import stats


def correlation(x,y,*,rank=False,seed=20261211,resamples=2000):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.ndim!=1 or x.shape!=y.shape or len(x)<5 or not np.isfinite([x,y]).all():
        raise ValueError('At least five paired finite independent subjects required')
    if np.ptp(x)==0 or np.ptp(y)==0:
        return {'n':len(x),'r':None,'p':None,'interval':None,'status':'constant_variable'}
    answer=stats.spearmanr(x,y) if rank else stats.pearsonr(x,y)
    index=np.random.default_rng(seed).integers(0,len(x),size=(resamples,len(x)))
    bx=x[index];by=y[index]
    if rank:bx=stats.rankdata(bx,axis=1);by=stats.rankdata(by,axis=1)
    bx=bx-bx.mean(axis=1,keepdims=True);by=by-by.mean(axis=1,keepdims=True)
    den=np.sqrt(np.sum(bx**2,axis=1)*np.sum(by**2,axis=1));valid=den>0
    boot=np.sum(bx[valid]*by[valid],axis=1)/den[valid]
    return {'n':len(x),'r':float(answer.statistic),'p':float(answer.pvalue),
            'interval':np.quantile(boot,[.025,.975]).tolist(),'resamples':resamples,'status':'complete'}


def partial_correlation(x,y,covariates,*,rank=False):
    x=np.asarray(x,float);y=np.asarray(y,float);c=np.asarray(covariates,float)
    if x.ndim!=1 or x.shape!=y.shape or c.ndim!=2 or len(c)!=len(x) or not np.isfinite(c).all() or not np.isfinite([x,y]).all():
        raise ValueError('Paired complete-case phenotype/covariate arrays required')
    if rank:x=stats.rankdata(x);y=stats.rankdata(y);c=stats.rankdata(c,axis=0)
    design=np.column_stack([np.ones(len(x)),c]);nuisance_rank=np.linalg.matrix_rank(design)
    df=len(x)-nuisance_rank-1
    if df<2:raise ValueError('Insufficient independent subjects for adjustment')
    rx=x-design@np.linalg.lstsq(design,x,rcond=None)[0];ry=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
    if np.std(rx)<1e-12 or np.std(ry)<1e-12:
        return {'n':len(x),'r':None,'p':None,'df':int(df),'status':'constant_residual'}
    r=float(np.corrcoef(rx,ry)[0,1]);t=r*np.sqrt(df/max(1-r*r,1e-15))
    return {'n':len(x),'r':r,'p':float(2*stats.t.sf(abs(t),df)),'df':int(df),'status':'complete'}


def oof_flow(features,observed,folds,*,ridge=.1):
    x=np.asarray(features,float);y=np.asarray(observed,float);f=np.asarray(folds)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or f.shape!=(len(x),) or len(set(f))<2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Complete subject-aligned features, original flow and independent folds required')
    pred=np.empty_like(y);mean_pred=np.empty_like(y)
    for fold in sorted(set(f)):
        train=f!=fold;query=~train
        mean=x[train].mean(axis=0);scale=np.maximum(x[train].std(axis=0),1e-8)
        a=(x[train]-mean)/scale;b=(x[query]-mean)/scale
        target_mean=y[train].mean(axis=0)
        coef=np.linalg.solve(a.T@a+ridge*np.eye(x.shape[1]),a.T@(y[train]-target_mean))
        pred[query]=np.clip(target_mean+b@coef,0,1);mean_pred[query]=target_mean
    return pred,mean_pred


def paired_error(first,second,truth,*,seed=20261211,resamples=2000):
    a=np.asarray(first,float);b=np.asarray(second,float);y=np.asarray(truth,float)
    if a.ndim!=2 or a.shape!=b.shape or a.shape!=y.shape or not np.isfinite([a,b,y]).all():
        raise ValueError('Complete common-target paired subject predictions required')
    difference=np.mean((a-y)**2-(b-y)**2,axis=1)
    index=np.random.default_rng(seed).integers(0,len(y),size=(resamples,len(y)))
    boot=difference[index].mean(axis=1)
    return {'n':len(y),'MSE_difference_first_minus_second':float(difference.mean()),
            'interval':np.quantile(boot,[.025,.975]).tolist(),
            'RMSE_first':float(np.sqrt(np.mean((a-y)**2))),
            'RMSE_second':float(np.sqrt(np.mean((b-y)**2)))}


def bh_adjust(values):
    p=np.asarray(values,float)
    if p.ndim!=1 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Explicit finite p values for the entire stated family required')
    order=np.argsort(p);ranked=p[order]*len(p)/np.arange(1,len(p)+1)
    adjusted=np.minimum(1,np.minimum.accumulate(ranked[::-1])[::-1]);answer=np.empty_like(p);answer[order]=adjusted
    return answer
