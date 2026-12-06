"""Proper raw-count predictive score, with prespecified support diagnostics."""
import numpy as np
from scipy.special import xlogy


def heldout_score(validation,probability,training,*,support_count=20):
    y,x=[np.asarray(v,float) for v in (validation,training)]
    if (y.ndim!=1 or y.shape!=x.shape or y.size<2 or not all(np.isfinite(v).all() for v in (y,x))
            or any(np.any(v<0) or np.any(v!=np.floor(v)) for v in (y,x))
            or type(support_count) is not int or support_count<1):
        raise ValueError('Aligned raw integer train/validation counts and positive support threshold required')
    total=float(y.sum())
    info={'valid':False,'validation_UMIs':int(total),'nll_per_read':None,'KL_per_read':None,
          'unseen_gene_UMI_fraction':float(y[x==0].sum()/total) if total>0 else None,
          'supported':{'valid':False,'genes':int(np.sum(x>=support_count)),'validation_UMIs':int(y[x>=support_count].sum()),'nll_per_read':None,'KL_per_read':None}}
    if probability is None:
        return {**info,'status':'source_profile_unavailable'}
    p=np.asarray(probability,float)
    if p.shape!=y.shape or not np.isfinite(p).all() or np.any(p<=0) or not np.isclose(p.sum(),1.,rtol=0,atol=1e-10):
        raise ValueError('Finite strictly positive normalized predictive probabilities required')
    if total==0:return {**info,'status':'zero_validation_library'}
    def values(count,profile):
        q=count/count.sum()
        return {'valid':True,'validation_UMIs':int(count.sum()),'nll_per_read':-float(q@np.log(profile)),
                'KL_per_read':float(np.sum(xlogy(q,q/profile)))}
    info.update(values(y,p));info['status']='raw_validation_counts_scored'
    supported=x>=support_count;mass=y[supported].sum()
    if supported.sum()>=2 and mass>0:
        info['supported'].update(values(y[supported],p[supported]/p[supported].sum()))
    return info
