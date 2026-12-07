"""Explicit RNA panel units for optional zero-refit author readouts."""
import numpy as np
from scipy import sparse
from emfm.models.count_mixture import rna_fractions_from_read_weights


def source_retained_rna(source,types,k,mask):
    source=sparse.csr_matrix(source,dtype=float);types=np.asarray(types);mask=np.asarray(mask,bool)
    if mask.shape!=(source.shape[1],) or not mask.any() or len(types)!=source.shape[0]:raise ValueError('Exact actual source and gene selection axes required')
    totals=np.asarray(source.sum(axis=1)).ravel();valid=totals>0
    normalized=source[valid].multiply(1/totals[valid,None]).tocsr();t=types[valid];mass=[]
    for j in range(k):
        rows=normalized[t==j]
        if not rows.shape[0]:raise ValueError('Actual source measurements per type required')
        mass.append(float(np.asarray(rows[:,mask].sum(axis=1)).mean()))
    mass=np.asarray(mass)
    if np.any(mass<=0) or np.any(mass>1+1e-12):raise ValueError('Positive retained source RNA mass required')
    return mass


def conditional_to_full_rna(conditional,retained):
    """Assume the type-specific source retained-RNA share transfers to queries."""
    conditional=np.asarray(conditional,float);retained=np.asarray(retained,float)
    if (conditional.ndim!=2 or retained.shape!=(conditional.shape[1],) or not np.isfinite(retained).all()
            or np.any(retained<=0) or np.any(retained>1+1e-12)
            or np.any(conditional<0) or not np.allclose(conditional.sum(axis=1),1,atol=1e-8,rtol=0)):
        raise ValueError('Finite conditional simplex and matched positive retained-RNA shares required')
    return rna_fractions_from_read_weights(conditional,retained)
