"""Only the preregistered early and first-lag observed count arrays are exposed."""
import numpy as np


def load_pair(path):
    with np.load(path,allow_pickle=False) as data:
        X,Y=[np.asarray(data['observed_'+str(i)]).copy() for i in (0,1)]
    if X.ndim!=2 or X.shape[1]!=2 or X.shape!=Y.shape or any(
        not np.isfinite(a).all() or np.any(a<0) or np.any(a!=np.floor(a)) for a in (X,Y)):
        raise ValueError('Two aligned nonnegative integer observed count arrays required')
    return X,Y


def attach_replay_metadata(items,baseline_rows):
    """The first simulator's dataset index contains no case/count labels."""
    reference={}
    for row in baseline_rows:
        if row['method']!='corrected-union':continue
        if row['dataset_id'] in reference:raise ValueError('Unique original baseline per dataset required')
        reference[row['dataset_id']]=row
    if len(reference)!=len(items):raise ValueError('Complete original baseline/index mapping required')
    result=[]
    for item in items:
        row=reference[item['dataset_id']]
        if row['seed']!=item['seed']:raise ValueError('Original observation seed mismatch')
        result.append({k:row[k] for k in ('dataset_id','seed','case','clones','replicate')})
    return result
