"""Optional array transport for an unchanged native BLADE computation."""


def in_memory(function,*args,**kwargs):
    """Disable automatic array memory maps; leave worker/backend settings alone."""
    from joblib import parallel_config
    with parallel_config(max_nbytes=None):
        return function(*args,**kwargs)


def svr_initialization(native,mean,variance,queries,*,workers):
    """Check the full original SVR initialization, without Framework/HPO."""
    import numpy as np
    if workers!=12:raise ValueError('The original twelve-worker diagnostic allocation is required')
    mean,variance,queries=[np.asarray(a,float) for a in [mean,variance,queries]]
    if (mean.ndim!=2 or variance.shape!=mean.shape or queries.ndim!=2 or len(queries)<1 or queries.shape[1]!=mean.shape[0]
            or not np.isfinite(mean).all() or not np.isfinite(variance).all() or np.any(variance<0)
            or not np.isfinite(queries).all() or np.any(queries<0) or np.any(queries.sum(1)<=0)):
        raise ValueError('Aligned complete original log-CPM reference and positive-depth query counts required')
    visible=np.all(variance>0,axis=1)
    if visible.sum()<mean.shape[1]:raise ValueError('Original source-variable-gene selection required')
    x=mean[visible].copy();y=queries[:,visible].T/queries.sum(1)[None,:]*1e6
    fractions,selected=in_memory(native,x,y,Nus=[.25,.5,.75],Njob=workers)
    fractions=np.asarray(fractions,float);selected=np.asarray(selected)
    if (fractions.shape!=(mean.shape[1],len(queries)) or not np.isfinite(fractions).all()
            or np.any(fractions<0) or not np.allclose(fractions.sum(0),1,atol=1e-8,rtol=0)
            or selected.dtype!=np.dtype(bool) or selected.shape!=(int(visible.sum()),) or not selected.all()):
        raise ValueError('Complete finite native SVR fractions and original fsel=0 gene retention required')
    return fractions,selected,dict(original_queries=len(queries),original_panel_genes=mean.shape[0],
        source_variable_genes=int(visible.sum()),types=mean.shape[1],reference_bytes=x.nbytes,query_bytes=y.nbytes,
        requested_workers=workers,Nus=[.25,.5,.75],joblib_max_nbytes=None,
        all_original_queries_used=True,native_fsel_default_preserved=True,
        component_diagnostic_only=True,full_framework_or_baseline_accuracy_completed=False)
