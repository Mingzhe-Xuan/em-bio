"""Actual donor/type reference pools and query-blind native adaptation roles."""
import hashlib
import json
import numpy as np
from scipy import sparse


def biological_task(source_counts,source_types,source_groups,queries,gene_ids,*,
                    dataset,fold,donor,condition,source_donors,components,query_ids,seed=0):
    """No evaluation truth enters this interface, including for hyperparameters."""
    x=sparse.csr_matrix(source_counts,copy=True)
    kinds=np.asarray(source_types);groups=np.asarray(source_groups,dtype=str)
    y=np.asarray(queries);genes=np.asarray(gene_ids,dtype=str)
    donors=list(source_donors);components=list(components);query_ids=list(query_ids)
    k=len(components)
    if type(seed) is not int or seed<0:raise ValueError('Nonnegative integer seed required')
    if (dataset not in ['kang','baron'] or not all(isinstance(v,str) and v for v in [fold,donor,condition])
            or k<2 or len(set(components))!=k
            or any(not isinstance(v,str) or not v for v in components)
            or len(donors)<3 or len(set(donors))!=len(donors) or donor in donors
            or any(not isinstance(v,str) or not v for v in donors)):
        raise ValueError('Original biological identity/types and at least three actual training donors required')
    if (kinds.shape!=(x.shape[0],) or groups.shape!=kinds.shape or kinds.dtype.kind not in 'iu'
            or set(kinds.tolist())!=set(range(k)) or set(groups.tolist())!=set(donors)
            or genes.ndim!=1 or len(genes)!=x.shape[1] or not len(genes)
            or y.ndim!=2 or y.shape[1]!=len(genes) or not len(y)
            or len(query_ids)!=len(y) or len(set(query_ids))!=len(query_ids)
            or any(not isinstance(q,str) or not q for q in query_ids)):
        raise ValueError('Complete original source, type, donor, feature and unique query axes required')
    for a in [x.data,y]:
        if not np.isfinite(a).all() or np.any(a<0) or np.any(a!=np.rint(a)) or np.any(a>2**53):
            raise ValueError('Finite supported original integer counts required')
    if np.any(y.sum(axis=1)<=0):raise ValueError('Every original unlabeled query must have positive panel support')
    x=x.astype(np.int64);y=y.astype(np.int64)
    validation=min(donors,key=lambda d:hashlib.sha256(
        (str(seed)+'|'+dataset+'|'+donor+'|'+d).encode()).digest())
    pools=[];audit=[];pool_donors=[];pure=[];ids=[]
    for d in donors:
        for kind in range(k):
            rows=np.flatnonzero((groups==d)&(kinds==kind))
            if not len(rows):raise ValueError('Every actual donor/type must have observed source cells')
            pool=sparse.csr_matrix(x[rows].sum(axis=0),dtype=np.int64)
            if pool.sum()<=0:raise ValueError('No fabricated counts for an unsupported donor/type pool')
            pools.append(pool);pool_donors.append(d);pure.append(kind)
            ids.append(fold+'|reference|'+d+'|type'+str(kind))
            audit.append({'donor':d,'component':components[kind],'source_row_indices':rows.tolist(),
                          'observed_source_cells':len(rows),'panel_counts':int(pool.sum())})
    n=len(pools);pool_donors=np.asarray(pool_donors,dtype=str)
    ids=ids+query_ids
    if len(set(ids))!=len(ids):raise ValueError('Source pool IDs and original query IDs must remain disjoint')
    counts=sparse.vstack(pools+[sparse.csr_matrix(y)],format='csr')
    if not np.array_equal(np.asarray(counts[:n].sum(0)),np.asarray(x.sum(0))):
        raise AssertionError('All actual source-cell counts must be conserved exactly')
    labels=np.full((n+len(y),k),np.nan);labels[:n]=np.eye(k)[pure]
    inner=np.flatnonzero(pool_donors!=validation);held=np.flatnonzero(pool_donors==validation)
    final=np.arange(n,dtype=int);query=np.arange(n,n+len(y),dtype=int)
    if (set(inner)&set(held) or set(inner)|set(held)!=set(final) or set(final)&set(query)
            or len(set(pool_donors[inner]))<2):
        raise AssertionError('Whole-donor inner validation and complete disjoint final/query roles required')
    roles={'inner_training':inner,'inner_validation':held,'final_training':final,'evaluation':query,
           'inner_reference':inner.copy(),'inner_calibration':np.empty(0,int),'validation':held.copy(),
           'final_reference':final.copy(),'final_calibration':np.empty(0,int),'query':query.copy()}
    arrays={'labels':labels,'gene_ids':genes.copy(),'sample_ids':np.asarray(ids,dtype=str),
            'sample_donors':np.r_[pool_donors,np.repeat(donor,len(y))],
            'groups':np.asarray(['pure:type'+str(i) for i in pure]+['unlabeled:'+q for q in query_ids]),
            'pure_components':np.r_[np.asarray(pure,int),np.full(len(y),-1,int)],**roles}
    for a in arrays.values():a.setflags(write=False)
    identity={'dataset':dataset,'fold':fold,'query_donor':donor,'condition':condition,'components':components,
        'source_donors':donors,'inner_validation_donor':validation,'seed':seed,
        'pooling_unit':'Observed reference cells summed per actual donor/type; pools are not new independent samples',
        'reference_pools':audit,'source_cell_measurements':x.shape[0],'pure_reference_pools':n,
        'unlabeled_query_rows':len(y),'real_mixture_training_or_calibration_labels':0,
        'evaluation_truth_seen_by_preparation':False,'paired_conditions_share_inner_donor_rule':True,
        'original_gene_ids_preserved':True,'original_query_counts_preserved':True,
        'gene_axis_sha256':hashlib.sha256(json.dumps(genes.tolist(),ensure_ascii=True,separators=(',',':')).encode()).hexdigest(),
        'target':'Original selected-panel observed RNA/UMI source fractions; no RNA-to-cell calibration'}
    return {'counts':counts,**arrays,'audit':identity}
