"""Bounded count-matrix diagnostics; inputs use cells by genes."""
import numpy as np
from scipy import sparse


def count_stats(matrix):
    if len(matrix.shape)!=2:raise ValueError('Two-dimensional matrix required')
    cells,genes=matrix.shape
    if cells==0 or genes==0:raise ValueError('Empty matrix axis')
    cell_sum=np.zeros(cells);gene_sum=np.zeros(genes)
    finite=negative=fractional=nonzero=0;maximum=None
    step=max(1, min(cells,1_000_000//genes))
    for start in range(0,cells,step):
        block=matrix[start:start+step]
        values=block.data if sparse.issparse(block) else np.asarray(block)
        mask=np.isfinite(values);finite+=int(np.count_nonzero(~mask))
        good=values[mask];negative+=int(np.count_nonzero(good<0))
        fractional+=int(np.count_nonzero(np.abs(good-np.rint(good))>1e-7))
        nonzero+=int(np.count_nonzero(values))
        if good.size:maximum=max(float(good.max()),maximum if maximum is not None else 0.)
        if not np.all(mask):continue
        cell_sum[start:start+block.shape[0]]=np.asarray(block.sum(axis=1)).ravel()
        gene_sum+=np.asarray(block.sum(axis=0)).ravel()
    valid=finite==0 and negative==0
    return {'shape':[cells,genes],'nonzero_entries':nonzero,'nonfinite_entries':finite,'negative_entries':negative,
        'fractional_entries':fractional,'nonnegative_finite':valid,'raw_integer_count_compatible':valid and fractional==0,
        'maximum':maximum,'sum':float(cell_sum.sum()) if finite==0 else None,
        'zero_cell_libraries':int(np.count_nonzero(cell_sum==0)) if finite==0 else None,
        'zero_gene_libraries':int(np.count_nonzero(gene_sum==0)) if finite==0 else None}


def relation_stats(matrices,kind):
    """Check only caller-declared channel relations, without clipping values."""
    if kind not in ('subset','sum','equal'):raise ValueError('Unknown declared relation')
    if (kind in ('subset','equal') and len(matrices)!=2) or (kind=='sum' and len(matrices)<3):raise ValueError('Wrong channel arity')
    shape=matrices[0].shape
    if any(m.shape!=shape for m in matrices):return {'checked':False,'reason':'shape_mismatch'}
    violations=0;max_abs=0.;nonfinite=0
    step=max(1,min(shape[0],1_000_000//shape[1]))
    for start in range(0,shape[0],step):
        blocks=[m[start:start+step] for m in matrices]
        arrays=[np.asarray(b.toarray() if sparse.issparse(b) else b,dtype=np.float64) for b in blocks]
        difference=arrays[0]-arrays[1] if kind in ('subset','equal') else sum(arrays[:-1])-arrays[-1]
        good=np.isfinite(difference);nonfinite+=int(np.count_nonzero(~good))
        if np.any(good):max_abs=max(max_abs,float(np.abs(difference[good]).max()))
        violations+=int(np.count_nonzero(difference[good]>1e-7 if kind=='subset' else np.abs(difference[good])>1e-7))
    return {'checked':True,'kind':kind,'violations':violations,'nonfinite_differences':nonfinite,
        'max_absolute_difference':max_abs,'passed':violations==0 and nonfinite==0}
