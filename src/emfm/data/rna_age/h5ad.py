"""Inspect H5AD counts and annotations without importing author pipelines."""
import h5py
import numpy as np
from scipy import sparse
from .matrix import count_stats,relation_stats


def _text(value):
    return value.decode('utf-8') if isinstance(value,bytes) else str(value)


def _values(node):
    if isinstance(node,h5py.Dataset):
        result=np.asarray(node[()])
        if result.ndim!=1:raise ValueError('Annotation column must be one-dimensional')
        return [None if isinstance(v,float) and not np.isfinite(v) else _text(v) for v in result]
    if 'codes' not in node or 'categories' not in node:raise ValueError('Unsupported annotation encoding')
    codes=np.asarray(node['codes'][()]);categories=_values(node['categories'])
    if codes.ndim!=1 or not np.issubdtype(codes.dtype,np.integer) or np.any(codes< -1) or np.any(codes>=len(categories)):
        raise ValueError('Invalid categorical codes')
    return [None if c==-1 else categories[c] for c in codes]


def _axis(group,expected):
    key=_text(group.attrs.get('_index','_index'))
    if key not in group:raise ValueError('Explicit dataframe index required')
    values=_values(group[key])
    if len(values)!=expected:raise ValueError('Axis length mismatch')
    return values,key,{'length':len(values),'unique':len(set(values)),'missing':sum(v is None or v=='' for v in values),
        'duplicates':len(values)-len(set(values))}


def _matrix(node,shape,max_nnz):
    if isinstance(node,h5py.Dataset):
        if node.shape!=shape or not np.issubdtype(node.dtype,np.number):raise ValueError('Dense shape/dtype mismatch')
        return node,{'encoding':'dense','duplicate_sparse_entries':0}
    encoding=_text(node.attrs.get('encoding-type',''))
    if encoding not in ('csr_matrix','csc_matrix'):raise ValueError('Unsupported count encoding')
    if tuple(node.attrs.get('shape',()))!=shape:raise ValueError('Sparse shape mismatch')
    if len(node['data'])>max_nnz:raise ValueError('Declared sparse-memory cap exceeded')
    data=np.asarray(node['data'][()]);indices=np.asarray(node['indices'][()]);indptr=np.asarray(node['indptr'][()])
    major,minor=shape if encoding=='csr_matrix' else shape[::-1]
    if (data.ndim!=1 or indices.ndim!=1 or indptr.ndim!=1 or len(data)!=len(indices) or len(indptr)!=major+1
        or not np.issubdtype(data.dtype,np.number) or not np.issubdtype(indices.dtype,np.integer) or not np.issubdtype(indptr.dtype,np.integer)
        or indptr[0]!=0 or indptr[-1]!=len(data) or np.any(np.diff(indptr)<0) or np.any(indices<0) or np.any(indices>=minor)):
        raise ValueError('Invalid sparse pointers/indices/data')
    constructor=sparse.csr_matrix if encoding=='csr_matrix' else sparse.csc_matrix
    original=constructor((data,indices,indptr),shape=shape)
    if np.any(~np.isfinite(data)) or np.any(data<0):raise ValueError('Invalid raw sparse values')
    canonical=original.copy();canonical.sum_duplicates();duplicates=len(data)-canonical.nnz
    return canonical.tocsr(),{'encoding':encoding,'duplicate_sparse_entries':int(duplicates),'source_mutated':False}


def audit_h5ad(path,*,relations=(),max_nnz=50_000_000):
    with h5py.File(path,'r') as file:
        if not all(key in file for key in ('obs','var','X')):raise ValueError('H5AD axes/X missing')
        obs=file['obs'];var=file['var'];obs_key=_text(obs.attrs.get('_index','_index'));var_key=_text(var.attrs.get('_index','_index'))
        if obs_key not in obs or var_key not in var:raise ValueError('H5AD explicit indexes missing')
        obs_values=_values(obs[obs_key]);var_values=_values(var[var_key]);shape=(len(obs_values),len(var_values))
        _,_,cell_axis=_axis(obs,shape[0]);_,_,gene_axis=_axis(var,shape[1])
        nodes={'X':file['X']}
        if 'layers' in file:nodes.update({'layers/'+key:file['layers'][key] for key in file['layers']})
        stats={}
        for key,node in nodes.items():
            matrix,encoding=_matrix(node,shape,max_nnz);stats[key]={**encoding,**count_stats(matrix)}
            del matrix
        annotations={}
        for key in obs:
            if key==obs_key:continue
            try:
                values=_values(obs[key])
                if len(values)!=shape[0]:raise ValueError('Annotation length mismatch')
                unique=sorted(set(v for v in values if v is not None))
                relevant=any(part in key.lower() for part in ('type','class','cluster','sample','mouse','animal','donor','batch','rep','condition','time','group'))
                annotations[key]={'length':len(values),'missing':sum(v is None for v in values),'n_unique':len(unique),
                    'values':unique if relevant and len(unique)<=100 else None,'biological_truth_provenance_verified':False}
            except ValueError as error:annotations[key]={'unsupported_or_invalid':str(error)}
        checked=[]
        for relation in relations:
            names=relation['channels']
            if any(name not in nodes for name in names):
                checked.append({**relation,'checked':False,'reason':'named_channel_absent'});continue
            matrices=[_matrix(nodes[name],shape,max_nnz)[0] for name in names]
            checked.append({**relation,**relation_stats(matrices,relation['kind'])});del matrices
        valid=all(m['nonnegative_finite'] for m in stats.values()) and all(a['duplicates']==0 and a['missing']==0 for a in (cell_axis,gene_axis))
        return {'format':'h5ad','shape':list(shape),'cell_axis':cell_axis,'gene_axis':gene_axis,'matrices':stats,'obs_columns':annotations,
            'declared_relations':checked,'numeric_axes_integrity_passed':valid,'annotation_provenance_verified':False,
            'independent_animals_verified':False,'labelling_calibration_verified':False,'benchmark_ready':False,
            'skipped_without_reading':['uns values','obsm','varm','obsp','varp','raw'],
            'uns_keys':list(file['uns'].keys()) if 'uns' in file else []}
