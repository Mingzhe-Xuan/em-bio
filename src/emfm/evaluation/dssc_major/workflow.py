"""Shared native search for actual unlabelled cohorts and matched timing."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from .core import rscript_call, csv_rows, select_parameters, fit_prepared


def source_tuning_anchors(source,types,groups,k,seed,audit):
    from emfm.evaluation.dssc_baseline.anchors import reference_anchor_batch
    # The existing validated wrapper accepts a prefix. It is source-derived
    # here and discarded; no real query can enter the tuning batch.
    prefix=np.asarray(source.sum(axis=0)).reshape(1,-1)
    batch,detail=reference_anchor_batch(prefix,source,types,groups,k,seed,count=32,
        heldout_donor=audit['donor'],allowed_donors=audit['source_donors'])
    return batch[1:].copy(),{**detail,'original_query_rows':0,'source_only_prefix_discarded':True}


def fixed_panel_batch(template,queries,output):
    from emfm.evaluation.dssc_baseline.adapter import simplex
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    with np.load(Path(template)/'panel.npz',allow_pickle=False) as z:positions=z['positions']
    y=np.asarray(queries,float)
    if y.ndim!=2 or len(y)<2 or len(positions)==0 or positions.max()>=y.shape[1] or positions.min()<0:
        raise ValueError('Complete original gene axis and multi-column native batch required')
    if not np.isfinite(y).all() or np.any(y<0) or np.any(y[:,positions].sum(1)<=0):
        raise ValueError('Finite nonnegative counts with positive selected-panel mass required')
    np.savetxt(output/'bulk.tsv',simplex(y[:,positions]).T*1e6,delimiter='\t')
    for name in ['reference.tsv','panel.npz']:shutil.copy2(Path(template)/name,output/name)
    return output


def full_search(prepared, author, output, seed, plan, rscript, *, workers=6, paper_only=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    refs=plan['lambdaC_paper'] if paper_only else plan['lambdaC_union']
    if not 1<=workers<=len(refs):raise ValueError('Explicit bounded search parallelism required')
    graphs=','.join(map(str,plan['lambda_graph']))
    def chunk(value):
        folder=output/('c'+str(value).replace('.','p'))
        seconds=rscript_call('search',author,folder,seed,[Path(prepared).resolve(),5,
            plan['cv_max_iter'],plan['cv_tolerance'],graphs,graphs,value],rscript)
        rows=csv_rows(folder/'cv.csv')
        for row in rows:row['folds']=5
        return rows,seconds
    began=perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:chunks=list(pool.map(chunk,refs))
    rows=[r for data,_ in chunks for r in data]
    expected=set(product(plan['lambda_graph'],plan['lambda_graph'],refs))
    observed={(r['lambda1'],r['lambda2'],r['lambdaC']) for r in rows}
    if len(rows)!=len(expected) or observed!=expected:raise ValueError('Every native grid outcome required')
    detail={'wall_seconds':perf_counter()-began,'sum_chunk_process_seconds':sum(t for _,t in chunks),
            'workers':workers,'candidates':len(rows),'native_cv_fits':len(rows)*5,
            'paper_grid_only':paper_only,'composition_labels_used':False}
    (output/'all-candidates.json').write_text(json.dumps(rows,indent=2))
    (output/'timing.json').write_text(json.dumps(detail,indent=2))
    return rows,detail


def cohort_fits(prepared, author, output, seed, plan, rscript, *, workers=6,search_mode='full'):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if search_mode=='full':
        rows,search=full_search(prepared,author,output/'search',seed,plan,rscript,workers=workers)
        selectors=['paper-pcc','code-pcc','paper-rmse']
    elif search_mode=='certified-pcc':
        from .certified import certified_pcc_search
        selectors=['paper-pcc','code-pcc']
        rows,search=certified_pcc_search(prepared,author,output/'search',seed,plan,rscript,selectors=selectors,workers=workers)
    else:raise ValueError('Explicit full-grid or exact certified-PCC search required')
    results={};cache={}
    for selector in selectors:
        params,score=select_parameters(rows,selector,plan);key=tuple(params.values())
        if key not in cache:
            cache[key]=fit_prepared(prepared,author,output/('fit-'+str(len(cache))),seed,params,
                                   plan['final_max_iter'],plan['final_tolerance'],rscript)
        values,stationary,native=cache[key]
        q=values['full-rna']
        if q.ndim!=2 or not np.isfinite(q).all() or np.any(q<0) or not np.allclose(q.sum(1),1,atol=1e-8,rtol=0):
            raise ValueError('Complete native full-source-panel RNA simplex required')
        results[selector]={'prediction':q.copy(),'stationarity_qualified':bool(stationary),
            'native_budget_output_valid':True,'parameters':params,'cv_score':score,'native':native}
    return results,search


def extend_predictions(original, additions):
    """Preserve every original array, including failures and extra method outputs."""
    required={'sample_ids','type_names','GPGA','GPGA__qualified'}
    if not required<=set(original):raise ValueError('Frozen original application predictions required')
    n,k=len(original['sample_ids']),len(original['type_names'])
    answer={name:np.asarray(a).copy() for name,a in original.items()}
    for name,(q,valid) in additions.items():
        if not name.startswith('DSSC-') or name in answer or name+'__qualified' in answer:
            raise ValueError('New DSSC method keys only; original methods cannot be overwritten')
        q=np.asarray(q,float);valid=np.asarray(valid)
        if q.shape!=(n,k) or valid.shape!=(n,) or valid.dtype!=np.dtype(bool):
            raise ValueError('Every original subject and type must retain its position')
        if valid.any() and (not np.isfinite(q[valid]).all() or np.any(q[valid]<0)
                or not np.allclose(q[valid].sum(1),1,atol=1e-8,rtol=0)):
            raise ValueError('Every eligible prediction must be a finite simplex')
        answer[name]=q.copy();answer[name+'__qualified']=valid.copy()
    return answer


def original_state_rows(generation, counts, qualified):
    """A saved query is reused exactly, never regenerated from a learned program."""
    import hashlib
    counts=np.asarray(counts);qualified=np.asarray(qualified)
    if counts.ndim!=2 or len(generation)!=25 or counts.shape[0]!=25 or qualified.shape!=(25,) or not qualified.all():
        raise ValueError('Complete original 25-query generator grid required')
    expected={(r,n) for r in [0,.25,.5,.75,1] for n in [11,23,37,53,71]}
    if {(r['strength'],r['noise_seed']) for r in generation}!=expected:
        raise ValueError('Original state/noise grid cannot change')
    for row,x in zip(generation,counts):
        if hashlib.sha256(np.asarray(x,dtype='<i8').tobytes()).hexdigest()!=row['counts_sha256']:
            raise ValueError('Saved original query-count hash does not match')
    return generation
