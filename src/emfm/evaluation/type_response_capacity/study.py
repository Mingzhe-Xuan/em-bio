"""Oracle cell-half capacity check before any new deployed EM implementation."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.models.type_response_capacity import response_bases,clr_profile,fit_projection,split_cells
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from .summary import summarize


def run_type_response_capacity(cases,plan,output):
    output=Path(output);started=perf_counter()
    if any((output/name).exists() for name in ['oracle-scores.jsonl','source-basis-audits.jsonl','summary.json']):raise FileExistsError('Fresh oracle capacity output required')
    if len(cases)!=plan['expected_pools'] or len({(c['dataset'],c['case_id']) for c in cases})!=len(cases):raise ValueError('Complete unique original cases required')
    for dataset,rule in plan['datasets'].items():
        selected=[c for c in cases if c['dataset']==dataset]
        if len(selected)!=rule['expected_pools'] or len({c['donor'] for c in selected})!=rule['expected_donors']:raise ValueError('Frozen biological units and pools required')
    rows=[];audits=[];splits=[];preparation_seconds=0.
    with (output/'oracle-scores.jsonl').open('x') as scores,(output/'source-basis-audits.jsonl').open('x') as basis_log:
        for case in cases:
            before=perf_counter();halves_by_seed={}
            for seed in plan['split_seeds']:
                try:
                    halves,audit=split_cells(case['target_cells'],case_id=case['case_id'],seed=seed)
                    halves_by_seed[seed]=(halves,None)
                    splits.append({'dataset':case['dataset'],'case_id':case['case_id'],'split_seed':seed,'types':audit})
                except (ValueError,FloatingPointError,RuntimeError) as error:
                    halves_by_seed[seed]=(None,type(error).__name__+': '+str(error));splits.append({'dataset':case['dataset'],'case_id':case['case_id'],'split_seed':seed,'error':halves_by_seed[seed][1]})
            preparation_seconds+=perf_counter()-before
            for pseudo in plan['pseudocounts']:
                before=perf_counter();mean=None;bases=None;basis_error=None
                try:
                    raw=np.asarray(case['training_counts'],float)
                    if raw.ndim!=3 or np.any(raw<0) or not np.isfinite(raw).all() or np.any(raw.sum(axis=1)<=0):raise ValueError('Finite nonnegative donor/gene/type training counts with positive libraries required')
                    smoothed=raw+pseudo;reference=np.transpose(smoothed/smoothed.sum(axis=1,keepdims=True),(1,2,0))
                    mean,bases,audit=response_bases(reference)
                    bases['no_change']=np.empty((mean.size,0))
                    if set(bases)!=set(plan['methods']):raise ValueError('Exact four frozen response settings required')
                except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
                    basis_error=type(error).__name__+': '+str(error);audit={'equal_rank':None,'eligible_equal_rank_comparison':False,'error':basis_error}
                audits.append({'dataset':case['dataset'],'case_id':case['case_id'],'pseudocount':pseudo,'training_donors':case['training_audit']['training_donors'],
                    'selected_gene_positions':case['genes'],'original_reference_replayed':case['original_reference_replayed'],**audit})
                basis_log.write(json.dumps(audits[-1],default=serializable,allow_nan=False)+'\n');basis_log.flush();preparation_seconds+=perf_counter()-before
                for seed,(halves,split_error) in halves_by_seed.items():
                    for fit_half,validation_half in [('A','B'),('B','A')]:
                        for method in plan['methods']:
                            before=perf_counter();info={k:case[k] for k in ['dataset','case_id','donor','condition']}
                            row={**info,'pseudocount':pseudo,'split_seed':seed,'direction':fit_half+'->'+validation_half,'method':method,
                                'rank':0 if method=='no_change' else audit['equal_rank'],'eligible_equal_rank':False,'fit_CLR_MSE':None,'validation_CLR_MSE':None,
                                'status':'unavailable','oracle':True,'target_pure_type_expression_used_for_oracle':True,'deployed_deconvolution_prediction':False}
                            try:
                                if basis_error or split_error:raise RuntimeError(basis_error or split_error)
                                a,b=[clr_profile(halves[key],pseudo) for key in (fit_half,validation_half)]
                                prediction,coefficients=fit_projection(mean,bases[method],a)
                                zero=any(np.any(halves[key].sum(axis=0)<=0) for key in ('A','B'))
                                row.update(fit_CLR_MSE=float(np.mean((prediction-a)**2)),validation_CLR_MSE=float(np.mean((prediction-b)**2)),
                                    coefficients=coefficients,coefficient_norm=float(np.linalg.norm(coefficients)),eligible_equal_rank=bool(audit['eligible_equal_rank_comparison'] and not zero),
                                    zero_panel_library_type_in_either_half=bool(zero),status='oracle_projection_computed')
                            except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
                                row.update(status='oracle_exception',error=type(error).__name__+': '+str(error))
                            row['seconds']=perf_counter()-before;rows.append(row);scores.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');scores.flush()
            print(json.dumps({'case_complete':case['dataset']+'|'+case['case_id'],'oracle_rows':len(rows)}),flush=True)
    if len(rows)!=plan['expected_rows'] or len(audits)!=plan['expected_basis_audits']:raise ValueError('Complete frozen oracle denominators required')
    write_json(output/'split-audits.json',splits)
    write_json(output/'case-replays.json',[{k:c[k] for k in ['dataset','case_id','donor','condition','original_reference_replayed','target_whole_pool_UMIs']} for c in cases])
    summary={'scope':plan['scope'],'observed_pools':len(cases),'oracle_rows':len(rows),'source_basis_audits':len(audits),'oracle_exceptions':sum(r['status']=='oracle_exception' for r in rows),
        'all_original_references_replayed':all(c['original_reference_replayed'] for c in cases),'preparation_seconds':preparation_seconds,
        'projection_seconds':sum(r['seconds'] for r in rows),'seconds':perf_counter()-started,'oracle_only':True,'deconvolution_accuracy_claim':False,
        'independent_validation_claim':False,'target_pure_type_expression_used_to_learn_directions':False,**summarize(rows,plan)}
    write_json(output/'summary.json',summary)
    if not summary['all_original_references_replayed']:raise RuntimeError('Original reference replay missing; outputs retained but completion withheld')
    return summary
