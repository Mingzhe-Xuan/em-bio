"""Reference-only panels and direct reuse of the unchanged GPGA estimators."""
import numpy as np
from scipy.optimize import nnls
from emfm.evaluation.count_supported_programs.inputs import source_reference
from emfm.evaluation.count_supported_programs.fitting import prepare_count_programs, fit_case
from emfm.models.count_mixture import fit_count_mixture


def source_pools(counts, sample_ids, type_labels, source_labels=None, *, pools=3):
    """Keep actual donors if available; otherwise create explicit library pools."""
    x=np.asarray(counts,float);ids=np.asarray(sample_ids,dtype=str);types=np.asarray(type_labels,dtype=str)
    if (x.ndim!=2 or len(x)!=len(ids) or ids.shape!=types.shape or len(set(ids))!=len(ids)
            or not np.isfinite(x).all() or np.any(x<0) or np.any(x.sum(axis=1)<=0)
            or type(pools) is not int or pools<1):
        raise ValueError('Unique sample-aligned positive reference libraries required')
    if source_labels is not None:
        sources=np.asarray(source_labels,dtype=str)
        if sources.shape!=ids.shape or np.any(sources==''):
            raise ValueError('Literal original source labels required')
    names=sorted(set(types));blocks=[];audit=[]
    for name in names:
        indices=np.flatnonzero(types==name)
        if source_labels is None:
            order=indices[np.argsort(ids[indices])]
            groups=[order[j::min(pools,len(order))] for j in range(min(pools,len(order)))]
            labels=['library-pool-'+str(j+1) for j in range(len(groups))]
        else:
            labels=sorted(set(sources[indices]));groups=[indices[sources[indices]==s] for s in labels]
        if sorted(i for group in groups for i in group)!=sorted(indices.tolist()):
            raise ValueError('Reference pools must exactly partition actual libraries')
        blocks.append(np.column_stack([x[group].sum(axis=0) for group in groups]))
        audit.append({'type':name,'source_labels':labels,'samples':[ids[group].tolist() for group in groups],
                      'source_unit':'original donor' if source_labels is not None else 'explicit pooled purified libraries'})
    return blocks,names,audit


def reference_panel(blocks, gene_ids, size):
    genes=np.asarray(gene_ids,dtype=str)
    if (not blocks or any(b.ndim!=2 or len(b)!=len(genes) or b.shape[1]<1 for b in blocks)
            or len(set(genes))!=len(genes) or type(size) is not int or not 4<=size<=len(genes)):
        raise ValueError('Gene-aligned reference sources and feasible fixed panel required')
    profiles=[]
    for b in blocks:
        if not np.isfinite(b).all() or np.any(b<0) or np.any(b.sum(axis=0)<=0):
            raise ValueError('Positive original reference counts required')
        profiles.append((b/b.sum(axis=0)).mean(axis=1))
    phi=np.column_stack(profiles);mean=phi.mean(axis=1)
    positive=phi>0
    ratio=np.divide(phi,mean[:,None],out=np.ones_like(phi),where=mean[:,None]>0)
    contribution=np.sum(np.where(positive,phi*np.log(np.maximum(ratio,1e-300)),0),axis=1)
    # Type-discriminating count mass; all inputs belong to the reference only.
    order=np.lexsort((genes,-contribution))[:size]
    return order,contribution[order]


def prepare_geometry(blocks, plan, identity):
    smooth=[.5/x.shape[1] for x in blocks]
    reference,common=source_reference(blocks,smooth)
    parts,audit,fit=prepare_count_programs(reference,blocks,plan,identity,
        common_reference=common,allow_fractional_counts=any(np.any(x!=np.rint(x)) for x in blocks))
    pooled=np.column_stack([reference[:,k,:x.shape[1]].mean(axis=1) for k,x in enumerate(blocks)])
    return reference,pooled,parts,audit,fit


def fit_query(counts, reference, pooled, parts, plan):
    y=np.asarray(counts,float)
    raw=fit_count_mixture(y,reference.reshape(len(y),-1),solver='squarem',max_iter=10000,tol=1e-10)
    base=fit_count_mixture(y,pooled,solver='squarem',max_iter=10000,tol=1e-10)
    coeff,residual=nnls(reference.reshape(len(y),-1),y/y.sum(),maxiter=10000)
    if coeff.sum()<=0:raise ValueError('NNLS produced no source contribution')
    qnn=(coeff/coeff.sum()).reshape(reference.shape[1:]).sum(axis=1)
    try:
        gpga=fit_case(y,reference,'shared_count4',parts,plan,
            raw_joint=raw['weights'].reshape(reference.shape[1:]),allow_fractional_counts=bool(np.any(y!=np.rint(y))))
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        gpga={'converged':False,'status':'application_query_exception',
              'error':type(exc).__name__+': '+str(exc),'optimizer_unchanged':True}
    return {'GPGA':gpga,'count-multi':{**raw,'weights':raw['weights'].reshape(reference.shape[1:]).sum(axis=1)},
            'count-pooled':base,'NNLS-multi':{'weights':qnn,'converged':True,'residual':float(residual)}}
