"""Training-only fixed inner roles for the independent task adaptation control."""
import hashlib
import numpy as np


def independent_adaptation_roles(fold, pure_components, groups, sample_ids):
    refs=np.asarray(fold['reference'],dtype=int);mixed=np.asarray(fold['training_mixture'],dtype=int);query=np.asarray(fold['evaluation'],dtype=int)
    pure=np.asarray(pure_components);groups=np.asarray(groups);ids=np.asarray(sample_ids,dtype=str)
    if len(pure)!=len(ids) or len(groups)!=len(ids) or len(set(ids))!=len(ids):raise ValueError('Complete unique source axes required')
    if set(refs)&(set(mixed)|set(query)) or set(mixed)&set(query) or set(groups[mixed])&set(groups[query]):
        raise ValueError('Whole outer compositions and pure references must be disjoint')
    train=[];validation=[]
    for component in np.unique(pure[refs]):
        if component<0:raise ValueError('Only pure sources form the reference split')
        rows=refs[pure[refs]==component]
        if len(rows)!=3:raise ValueError('Exactly three source libraries per component required')
        order=sorted(rows,key=lambda i:hashlib.sha256(('native-adapt-pure-v1:'+ids[i]).encode()).digest())
        validation.append(order[0]);train.extend(order[1:])
    compositions=np.unique(groups[mixed])
    if len(compositions)!=5:raise ValueError('Exactly five outer-training compositions required')
    reserved=min(compositions,key=lambda g:hashlib.sha256(('native-adapt-composition-v1:'+str(g)).encode()).digest())
    validation.extend(mixed[groups[mixed]==reserved]);train.extend(mixed[groups[mixed]!=reserved])
    final=np.sort(np.concatenate([refs,mixed]))
    if set(train)|set(validation)!=set(final) or set(train)&set(validation):raise ValueError('Exact final label partition required')
    return {'inner_training':np.asarray(sorted(train),dtype=int),'inner_validation':np.asarray(sorted(validation),dtype=int),
            'final_training':final,'evaluation':query,'reserved_inner_composition':str(reserved)}
