"""Closed-form oracle fitting and independent held-out cell-half evaluation."""
import hashlib
import numpy as np
from scipy import sparse


def clr_profile(counts,pseudocount):
    counts=np.asarray(counts,float)
    if counts.ndim!=2 or min(counts.shape)<1 or not np.isfinite(counts).all() or np.any(counts<0) or not np.isfinite(pseudocount) or pseudocount<=0:
        raise ValueError('Finite nonnegative gene/type counts and positive pseudocount required')
    value=np.log(counts+pseudocount)
    return value-value.mean(axis=0,keepdims=True)


def fit_projection(mean,basis,fit_clr):
    mean,basis,fit_clr=[np.asarray(x,float) for x in (mean,basis,fit_clr)]
    if (mean.ndim!=2 or mean.shape!=fit_clr.shape or basis.ndim!=2 or basis.shape[0]!=mean.size
            or not all(np.isfinite(x).all() for x in (mean,basis,fit_clr))
            or not np.allclose(basis.T@basis,np.eye(basis.shape[1]),rtol=0,atol=1e-10)):
        raise ValueError('Aligned finite profiles and orthonormal source directions required')
    coefficients=basis.T@(fit_clr-mean).reshape(-1)
    prediction=mean+(basis@coefficients).reshape(mean.shape)
    return prediction,coefficients


def split_cells(cells_by_type,*,case_id,seed):
    if not cells_by_type or not isinstance(case_id,str) or not case_id or type(seed) is not int or seed<0:
        raise ValueError('Ordered source cell groups, explicit case identity and nonnegative split seed required')
    matrices=[sparse.csr_matrix(x) for x in cells_by_type];genes=matrices[0].shape[1]
    if genes<1 or any(m.shape[0]<2 or m.shape[1]!=genes or not np.isfinite(m.data).all() or np.any(m.data<0) or np.any(m.data!=np.floor(m.data)) for m in matrices):
        raise ValueError('At least two cells per type with aligned nonnegative integer counts required')
    halves={'A':[],'B':[]};audits=[]
    for k,matrix in enumerate(matrices):
        derived=int.from_bytes(hashlib.sha256((str(seed)+'|'+case_id+'|'+str(k)).encode()).digest()[:8],'big')
        order=np.random.default_rng(derived).permutation(matrix.shape[0]);mid=matrix.shape[0]//2
        indices={'A':np.sort(order[:mid]),'B':np.sort(order[mid:])}
        if len(np.intersect1d(indices['A'],indices['B'])) or len(np.union1d(indices['A'],indices['B']))!=matrix.shape[0]:raise AssertionError('Disjoint full observed-cell coverage required')
        for name,index in indices.items():halves[name].append(np.asarray(matrix[index].sum(axis=0)).ravel())
        audits.append({'type_position':k,'cells':matrix.shape[0],'half_cells':{name:len(index) for name,index in indices.items()},
            'half_local_row_index_SHA256':{name:hashlib.sha256(np.asarray(index,dtype='<i8').tobytes()).hexdigest() for name,index in indices.items()},
            'derived_seed':derived,'disjoint_full_cell_coverage':True})
    return {name:np.stack(value,axis=1) for name,value in halves.items()},audits
