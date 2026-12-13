"""Exact argmax certificate for the author's rounded source-Pearson score."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import rscript_call,csv_rows,select_parameters


def pcc_bound_selection(evaluate,fallback,plan,selectors=('paper-pcc','code-pcc')):
    if not selectors or len(set(selectors))!=len(selectors) or any(s not in ['paper-pcc','code-pcc'] for s in selectors):
        raise ValueError('Only bounded source-Pearson selectors admit this certificate')
    if not plan['lambda_graph'] or plan['lambda_graph'][0]!=0:
        raise ValueError('Zero graph penalties must be the first native grid block')
    refs=plan['lambdaC_union'] if len(set(selectors))>1 else plan['lambdaC_paper'] if selectors[0]=='paper-pcc' else plan['lambdaC_code']
    for name in selectors:
        domain=plan['lambdaC_paper'] if name=='paper-pcc' else plan['lambdaC_code']
        if [v for v in refs if v in domain]!=domain:
            raise ValueError('Union traversal must preserve each original reference-penalty order')
    rows=[];certified={};prefix_calls=0
    for value in refs:
        row=dict(evaluate(value));prefix_calls+=1
        if (row['folds'],row['lambda1'],row['lambda2'],row['lambdaC'])!=(5,0,0,value):
            raise ValueError('Exact first native grid block and fivefold score required')
        score=row['PCC.C']
        if np.isfinite(score) and not -1<=score<=1:raise ValueError('Pearson score violates its certified bound')
        rows.append(row)
        for name in selectors:
            if name in certified:continue
            try:parameters,best=select_parameters(rows,name,plan)
            except ValueError:continue
            # A rounded score close to one is insufficient. Only the exact
            # attainable upper bound certifies that no later row can win.
            if best['PCC.C']==1.:certified[name]={'parameters':parameters,'score':1.}
        if len(certified)==len(set(selectors)):
            return rows,{'certified':True,'certificates':certified,'prefix_candidates':prefix_calls,
                'selection_rule':'Exact rounded Pearson upper bound1 plus original first-tie order',
                'fallback_full_grid':False}
    full=fallback()
    for row in rows:
        peers=[r for r in full if (r['folds'],r['lambda1'],r['lambda2'],r['lambdaC'])==(5,0,0,row['lambdaC'])]
        if len(peers)!=1:raise ValueError('Every first-block candidate must appear in the full fallback')
        for key in ['PCC.C','RMSE.C','PCC.T','RMSE.T']:
            if key in row and not np.isclose(row[key],peers[0][key],atol=1e-12,rtol=0,equal_nan=True):
                raise ValueError('Unchanged native prefix/full scores must replay')
    return full,{'certified':False,'certificates':certified,'prefix_candidates':prefix_calls,
                 'fallback_full_grid':True,'selection_rule':'Unchanged full-grid selection; no approximate certificate'}


def certified_pcc_search(prepared,author,output,seed,plan,rscript,*,selectors=('paper-pcc','code-pcc'),workers=6):
    from .workflow import full_search
    output=Path(output);output.mkdir(parents=True,exist_ok=False);times=[];fallback_detail={}
    def evaluate(value):
        folder=output/('prefix-c'+str(value).replace('.','p'))
        seconds=rscript_call('search',author,folder,seed,[Path(prepared).resolve(),5,plan['cv_max_iter'],
            plan['cv_tolerance'],'0','0',value],rscript)
        times.append(seconds);rows=csv_rows(folder/'cv.csv')
        if len(rows)!=1:raise ValueError('One exact native candidate required')
        return {**rows[0],'folds':5}
    def fallback():
        rows,detail=full_search(prepared,author,output/'full-fallback',seed,plan,rscript,
            workers=workers,paper_only=tuple(selectors)==('paper-pcc',))
        fallback_detail.update(detail);return rows
    start=perf_counter();rows,proof=pcc_bound_selection(evaluate,fallback,plan,selectors)
    detail={**proof,'wall_seconds':perf_counter()-start,'prefix_process_seconds':sum(times),
            'native_cv_fits':proof['prefix_candidates']*5+fallback_detail.get('native_cv_fits',0),
            'source_score_only':True,'algorithm_or_final_fit_changed':False,'fallback_timing':fallback_detail}
    (output/'all-candidates.json').write_text(json.dumps(rows,indent=2))
    (output/'timing.json').write_text(json.dumps(detail,indent=2))
    return rows,detail
