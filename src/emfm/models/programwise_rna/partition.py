"""Source co-response groups; full type responses need not share a direction."""
import numpy as np
from emfm.models.program_profile.partition import source_partition


def response_partition(reference,groups,*,mode='type_specific',max_iter=200,actual_template_counts=None):
    if mode=='common':return source_partition(reference,groups,max_iter=max_iter)
    r=np.asarray(reference,float)
    if (mode!='type_specific' or r.ndim!=3 or min(r.shape)<2 or not np.isfinite(r).all() or np.any(r<=0)
        or not np.allclose(r.sum(axis=0),1,atol=1e-10,rtol=0) or type(groups) is not int or not 1<=groups<=len(r)):
        raise ValueError('Positive normalized training reference and feasible groups required')
    sizes=[r.shape[2]]*r.shape[1] if actual_template_counts is None else list(actual_template_counts)
    if len(sizes)!=r.shape[1] or any(type(n) is not int or not 1<=n<=r.shape[2] for n in sizes):raise ValueError('Actual source width per type required')
    features=[]
    for k,n in enumerate(sizes):
        effect=np.log(r[:,k,:n]);effect-=effect.mean(axis=1,keepdims=True);effect-=effect.mean(axis=0,keepdims=True);features.append(effect)
    features=np.column_stack(features)
    if groups==1:return np.zeros(len(r),int),{'groups':1,'mode':mode,'target_used':False}
    centers=[features[np.argmax(np.sum((features-features.mean(axis=0))**2,axis=1))].copy()]
    for _ in range(groups-1):
        distance=np.min(np.sum((features[:,None,:]-np.stack(centers)[None,:,:])**2,axis=2),axis=1);i=int(np.argmax(distance))
        if distance[i]<=1e-24:raise ValueError('No distinct response directions; no invented groups')
        centers.append(features[i].copy())
    centers=np.stack(centers);previous=None
    for iteration in range(max_iter):
        assignment=np.argmin(np.sum((features[:,None,:]-centers[None,:,:])**2,axis=2),axis=1)
        if any(not np.any(assignment==j) for j in range(groups)):raise ValueError('Empty response group; no silent repair')
        if previous is not None and np.array_equal(previous,assignment):break
        previous=assignment.copy();centers=np.stack([features[assignment==j].mean(axis=0) for j in range(groups)])
    else:raise RuntimeError('Source grouping budget exhausted')
    return assignment,{'groups':groups,'mode':mode,'source_donors':r.shape[2],'target_used':False,'iterations':iteration+1,
        'sizes':np.bincount(assignment),'type_specific_response_features':True,'actual_template_counts':sizes,
        'duplicate_padding_used_as_source_evidence':False,'clusters_are_not_named_biological_pathways':True}
