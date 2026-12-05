"""Only the three observed snapshots are accessible to fitting."""
import numpy as np


def load_observed_snapshots(path):
    with np.load(path,allow_pickle=False) as data:
        arrays=[np.asarray(data['observed_'+str(i)]).copy() for i in range(3)]
    if any(a.ndim!=2 or a.shape[1]!=2 or a.shape!=arrays[0].shape or not np.all(np.isfinite(a)) or
           np.any(a<0) or np.any(a!=np.floor(a)) for a in arrays):
        raise ValueError('Three aligned nonnegative integer observation arrays required')
    return arrays
