"""Non-adaptive signature control with the same full-RNA readout."""
import numpy as np
from scipy.optimize import nnls


def fixed_signature_nnls(queries,signature,retained=None):
    y=np.asarray(queries,float);phi=np.asarray(signature,float)
    if y.ndim!=2 or phi.ndim!=2 or y.shape[1]!=phi.shape[0] or not len(y) or phi.shape[1]<2:
        raise ValueError('Aligned complete sample/gene/type axes required')
    if not np.isfinite(y).all() or not np.isfinite(phi).all() or np.any(y<0) or np.any(phi<0):
        raise ValueError('Finite nonnegative counts and signatures required')
    mass=phi.sum(0);retained=np.ones(len(mass)) if retained is None else np.asarray(retained,float)
    if retained.shape!=mass.shape or not np.isfinite(retained).all() or np.any(retained<=0) or np.any(retained>1+1e-10) or np.any(mass<=0) or np.any(y.sum(1)<=0):
        raise ValueError('Positive signature, query and retained RNA masses required')
    coefficients=np.stack([nnls(phi,row/row.sum()*1e6)[0] for row in y])
    contribution=coefficients*mass[None,:]/retained[None,:]
    if np.any(contribution.sum(1)<=0):raise ValueError('Source signature must explain positive query expression')
    return contribution/contribution.sum(1,keepdims=True)
