"""Training-reference-only read-fraction pseudo mixtures for stronger controls."""
import numpy as np
from scipy import sparse


def select_pure_references(values,components,sample_ids,rows,forbidden_rows):
    ids=np.asarray(sample_ids);rows=np.asarray(rows);forbidden=np.asarray(forbidden_rows)
    labels=np.asarray(components)
    if (len(values.shape)!=2 or ids.ndim!=1 or values.shape[0]!=len(ids) or labels.shape!=ids.shape
            or len(set(ids.tolist()))!=len(ids) or rows.ndim!=1 or not len(rows)
            or not np.issubdtype(rows.dtype,np.integer) or len(set(rows.tolist()))!=len(rows)
            or np.any(rows<0) or np.any(rows>=len(ids)) or set(rows.tolist())&set(forbidden.tolist())
            or not np.isfinite(labels[rows]).all() or np.any(labels[rows]<0)
            or np.any(labels[rows]!=np.rint(labels[rows]))):
        raise ValueError('Exact unique permitted pure reference rows disjoint from held rows required')
    return sparse.csr_matrix(values)[rows].copy(),labels[rows].astype(int),ids[rows].copy()


def pseudomixture_batches(reference_values,components,reference_ids,spec,*,component_count,batch_size=32):
    x=sparse.csr_matrix(reference_values,dtype=float);components=np.asarray(components);ids=np.asarray(reference_ids)
    n=spec['samples'];n_pure=spec['pure_per_component'];minimum=spec['minimum_references_per_component'];seed=spec['seed']
    alphas=np.asarray(spec['dirichlet_alphas'],dtype=float)
    if (x.ndim!=2 or x.shape[1]<1 or len(ids)!=x.shape[0] or ids.ndim!=1 or len(set(ids.tolist()))!=len(ids)
            or any(not str(i).strip() for i in ids) or components.shape!=(len(ids),)
            or not np.issubdtype(components.dtype,np.integer) or np.any(components<0)
            or not np.isfinite(x.data).all() or np.any(x.data<0)
            or any(type(v) is not int or v<0 for v in (n,n_pure,seed)) or n<1
            or type(minimum) is not int or minimum<1 or type(batch_size) is not int or batch_size<1
            or alphas.ndim!=1 or not len(alphas) or not np.isfinite(alphas).all() or np.any(alphas<=0)):
        raise ValueError('Finite nonnegative reference profiles, unique IDs and valid fixed synthesis specification required')
    k=component_count
    if type(k) is not int or k<2 or np.any(components>=k) or n_pure*k>n or any(np.sum(components==j)<minimum for j in range(k)):
        raise ValueError('Every contiguous component needs enough pure references and a valid sample budget')
    totals=np.asarray(x.sum(axis=1)).ravel();depths=np.rint(totals).astype(np.int64)
    if np.any(~np.isfinite(totals)) or np.any(depths<1):raise ValueError('Positive finite training-reference library depths required')
    profiles=x.multiply(1/totals[:,None]).tocsr();groups=[np.flatnonzero(components==j) for j in range(k)]
    rng=np.random.default_rng(seed);counts=[];targets=[];source_rows=[];libraries=[];alpha_records=[]
    for i in range(n):
        selected=np.asarray([rng.choice(g) for g in groups])
        if i<n_pure*k:
            q=np.eye(k)[i%k];alpha=0.
        else:
            alpha=float(rng.choice(alphas));q=rng.dirichlet(np.full(k,alpha))
        depth=int(rng.choice(depths));prob=np.asarray(q@profiles[selected]).ravel();prob/=prob.sum()
        counts.append(rng.multinomial(depth,prob));targets.append(q);source_rows.append(selected)
        libraries.append(depth);alpha_records.append(alpha)
        if len(counts)==batch_size or i==n-1:
            chosen=np.asarray(source_rows,dtype=int)
            yield {'counts':sparse.csr_matrix(np.asarray(counts,dtype=np.int64)),
                'read_fractions':np.asarray(targets),'source_reference_rows':chosen,'source_reference_ids':ids[chosen],
                'library_totals':np.asarray(libraries,dtype=np.int64),'dirichlet_alpha':np.asarray(alpha_records),
                'target':'Generating read-contribution parameter; requires real training calibration for RNA/cell fractions'}
            counts=[];targets=[];source_rows=[];libraries=[];alpha_records=[]
