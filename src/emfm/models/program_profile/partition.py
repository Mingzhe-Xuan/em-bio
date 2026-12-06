"""Training-only groups with similar common donor-response vectors."""
import numpy as np


def source_partition(reference,groups,*,max_iter=200):
    r=np.asarray(reference,float)
    if (r.ndim!=3 or min(r.shape)<2 or not np.isfinite(r).all() or np.any(r<=0)
        or not np.allclose(r.sum(axis=0),1.,atol=1e-10,rtol=0) or type(groups) is not int or not 1<=groups<=len(r)):
        raise ValueError('Original normalized gene/type/source references and feasible group count required')
    effect=np.log(r);effect-=effect.mean(axis=2,keepdims=True);effect-=effect.mean(axis=0,keepdims=True)
    common=effect.mean(axis=1)
    if groups==1:return np.zeros(len(r),dtype=int),{'groups':1,'source_donors':r.shape[2],'target_used':False,'squared_error':float(np.sum((common-common.mean(axis=0))**2))}
    centers=[common[np.argmax(np.sum((common-common.mean(axis=0))**2,axis=1))].copy()]
    for _ in range(groups-1):
        distance=np.min(np.sum((common[:,None,:]-np.stack(centers)[None,:,:])**2,axis=2),axis=1)
        index=int(np.argmax(distance))
        if distance[index]<=1e-24:raise ValueError('Insufficient distinct source-response vectors; no invented groups')
        centers.append(common[index].copy())
    centers=np.stack(centers);previous=None
    for iteration in range(max_iter):
        assignment=np.argmin(np.sum((common[:,None,:]-centers[None,:,:])**2,axis=2),axis=1)
        if any(not np.any(assignment==j) for j in range(groups)):raise ValueError('Empty response group; no silent repair')
        if previous is not None and np.array_equal(previous,assignment):break
        previous=assignment.copy();centers=np.stack([common[assignment==j].mean(axis=0) for j in range(groups)])
    else:raise RuntimeError('Source-response grouping failed convergence')
    return assignment,{'groups':groups,'source_donors':r.shape[2],'target_used':False,'iterations':iteration+1,
        'sizes':np.bincount(assignment).tolist(),'squared_error':float(np.sum((common-centers[assignment])**2)),
        'common_response_assumption_validated':False,'clusters_are_not_named_biological_pathways':True}


def matched_random_partition(groups,*,seed):
    groups=np.asarray(groups)
    if groups.ndim!=1 or not np.issubdtype(groups.dtype,np.integer):raise ValueError('Gene-aligned integer groups required')
    return np.random.default_rng(seed).permutation(groups)
