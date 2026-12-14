"""Reference units, source-only probes, and complete-grid evidence contracts."""
import numpy as np
from scipy import sparse


def native_R_seed(seed):
    if isinstance(seed,(bool,np.bool_)) or not isinstance(seed,(int,np.integer)) or not 0<=seed<2**32:
        raise ValueError('One exact nonnegative uint32 inference seed required')
    return int(seed)%2147483647


def reference_view(source,types,groups,k,unit,excluded=None):
    x=sparse.csr_matrix(source,dtype=float,copy=True);t=np.asarray(types,int);g=np.asarray(groups,str)
    if (x.ndim!=2 or t.shape!=(x.shape[0],) or g.shape!=t.shape or set(t)!=set(range(k))
            or not np.isfinite(x.data).all() or np.any(x.data<0)):
        raise ValueError('Aligned nonnegative original reference measurements required')
    if unit not in ['single-cell','RNA-library']:raise ValueError('Declared physical reference unit required')
    if excluded is not None and str(excluded) in set(g):raise ValueError('Whole query donor must be excluded')
    if unit=='RNA-library':
        totals=np.asarray(x.sum(1)).ravel()
        if np.any(totals<=0):raise ValueError('Positive actual reference libraries required')
        x=x.multiply((1e6/totals)[:,None]).tocsr()
        native_groups=np.asarray(['measurement-'+str(i) for i in range(len(t))])
    else:native_groups=g.copy()
    for j in range(k):
        if len(set(native_groups[t==j]))<2:
            raise ValueError('Two actual reference groups per type required; no fabricated replication')
    # Aliases are a bijection of actual donors or measured library rows.
    ordered=list(dict.fromkeys(native_groups.tolist()));lookup={v:i for i,v in enumerate(ordered)}
    encoded=np.asarray(['group'+str(lookup[v]) for v in native_groups])
    return x,t,encoded,{'unit':unit,'actual_rows':len(t),'original_groups':g.tolist(),
        'native_group_provenance':ordered,'normalized_equal_RNA_exposure':unit=='RNA-library',
        'biological_donors_claimed':unit=='single-cell'}


def probe_weights(k,n,seed):
    if type(k) is not int or k<2 or type(n) is not int or n<2*k:
        raise ValueError('Enough fixed source-derived support for every type required')
    rng=np.random.default_rng(seed)
    return rng.dirichlet(np.ones(k),n),rng.dirichlet(np.ones(k),n)


def case_probe_count(real_rows,k,policy,probes):
    if real_rows<1 or policy not in ['structural','always','none']:raise ValueError('Declared observed-case design required')
    if policy=='always':return probes
    if policy=='none':return 0
    return probes if real_rows<4 or round(real_rows*.5)<k else 0


def extend_arrays(original,additions):
    if not {'sample_ids','type_names','GPGA','GPGA__qualified'}<=set(original):
        raise ValueError('Frozen application subject/type axes and predictions required')
    n=len(original['sample_ids']);k=len(original['type_names']);out={key:np.asarray(v).copy() for key,v in original.items()}
    for name,(q,valid) in additions.items():
        if not name.startswith(('MuSiC','MuSiC2')) or name in out:raise ValueError('Only new MuSiC-family settings may be appended')
        q=np.asarray(q,float);valid=np.asarray(valid,bool)
        if q.shape!=(n,k) or valid.shape!=(n,):raise ValueError('Every original subject and type required')
        if valid.any() and (not np.isfinite(q[valid]).all() or np.any(q[valid]<0)
                or not np.allclose(q[valid].sum(1),1,atol=1e-7,rtol=0)):
            raise ValueError('Valid original-panel RNA simplex required')
        out[name]=q.copy();out[name+'__qualified']=valid.copy()
    return out


def complete_summary(folds,expected):
    if len(folds)!=expected or len({r['fold'] for r in folds})!=expected:
        raise ValueError('Every unique original fold, including failures, is required')
    result={'folds':expected,'finite_folds':sum(r['budget_valid'] for r in folds),
            'author_stopped_folds':sum(r['author_stopped'] for r in folds)}
    for flag,name in [('budget_valid','budget_RMSE'),('author_stopped','strict_RMSE')]:
        result[name]=float(np.sqrt(np.mean([r['MSE'] for r in folds]))) if all(r[flag] and r['budget_valid'] for r in folds) else None
    return result
