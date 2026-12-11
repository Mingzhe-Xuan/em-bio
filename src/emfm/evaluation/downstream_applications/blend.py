"""Exact GPGA reference geometry and non-overwriting native-BLEND extensions."""
import numpy as np
from scipy import sparse

METHODS=('blend-default-full-rna','blend-emmap-full-rna')


def native_reference(reference, widths):
    phi=np.asarray(reference,float)
    if (phi.ndim!=3 or len(widths)!=phi.shape[1] or not np.isfinite(phi).all() or np.any(phi<=0)
            or not np.allclose(phi.sum(axis=0),1,atol=1e-10,rtol=0)
            or any(type(w) is not int or not 1<=w<=phi.shape[2] for w in widths)):
        raise ValueError('Positive normalized original template geometry and actual source widths required')
    rows=[];types=[];groups=[]
    for k,width in enumerate(widths):
        if width<phi.shape[2] and not np.array_equal(phi[:,k,width:],np.repeat(phi[:,k,:1],phi.shape[2]-width,axis=1)):
            raise ValueError('Only exact numerical aliases may be removed, not actual distinct templates')
        rows.append(phi[:,k,:width].T);types.extend([k]*width)
        groups.extend('type'+str(k)+'|source'+str(j).zfill(4) for j in range(width))
    return sparse.csr_matrix(np.vstack(rows)),np.asarray(types,int),np.asarray(groups)


def extend_arrays(original, additions):
    if not {'sample_ids','type_names','GPGA','GPGA__qualified'}<=set(original):
        raise ValueError('Original subject/type axes and frozen GPGA predictions required')
    n=len(original['sample_ids']);k=len(original['type_names'])
    answer={name:np.asarray(value).copy() for name,value in original.items()}
    for name,(prediction,qualified) in additions.items():
        if name not in METHODS or name in answer or name+'__qualified' in answer:
            raise ValueError('Only new named BLEND settings; never replace an original method')
        q=np.asarray(prediction,float);valid=np.asarray(qualified)
        if q.shape!=(n,k) or valid.shape!=(n,) or valid.dtype!=np.dtype(bool):
            raise ValueError('Complete original subject/type axes and boolean qualification required')
        if valid.any() and (not np.isfinite(q[valid]).all() or np.any(q[valid]<0)
                or not np.allclose(q[valid].sum(axis=1),1,atol=1e-6,rtol=0)):
            raise ValueError('Qualified native predictions must be normalized original-panel RNA shares')
        answer[name]=q.copy();answer[name+'__qualified']=valid.copy()
    return answer
