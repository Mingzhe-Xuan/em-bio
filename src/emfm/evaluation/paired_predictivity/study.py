"""All planned oracle predictions, proper raw count scores and failures."""
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.models.paired_predictivity import source_pair,predict_profiles
from emfm.models.source_precision import heldout_score
from emfm.models.type_response_capacity import split_cells
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from .summary import summarize


def run_paired_predictivity(cases,plan,output):
    output=Path(output);started=perf_counter()
    if any((output/n).exists() for n in ['scores.jsonl.gz','summary.json','source-pair-audits.jsonl']):raise FileExistsError('Fresh paired-predictivity output required')
    if len(cases)!=plan['expected_donors'] or len({c['donor'] for c in cases})!=len(cases):raise ValueError('Complete unique paired donors required')
    if any(c['states']!=plan['states'] or len(c['types'])!=plan['expected_types'] or c['donor'] in c['training_donors'] or not c['all_original_replays'] for c in cases):raise ValueError('Original paired axes/replays and whole query exclusion required')
    rows=[];sources=[];splits=[];attempts=[];arrays={};source_seconds=0.
    with gzip.open(output/'scores.jsonl.gz','xt',encoding='utf-8') as score_stream,(output/'source-pair-audits.jsonl').open('x') as source_stream,(output/'query-split-audits.jsonl').open('x') as split_stream,(output/'prediction-attempts.jsonl').open('x') as attempt_stream:
        for i,case in enumerate(cases):
            models={}
            for p,pc in enumerate(plan['source_pseudocounts']):
                before=perf_counter();key='case'+str(i)+'_p'+str(p)
                try:
                    fit=source_pair(case['training_counts'],pseudocount=pc,gamma=plan['gamma']);models[pc]=fit;audit={**fit['audit'],'status':'source_closed_form_complete'}
                    for state in range(2):
                        for name in ['means','effects','inverses']:arrays[key+'_'+name+str(state)]=fit[name][state]
                except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
                    audit={'eligible':False,'status':'source_exception','error':type(error).__name__+': '+str(error)}
                audit={**audit,'donor':case['donor'],'pseudocount':pc,'training_donors':case['training_donors'],'selected_gene_positions':case['genes'],'array_key':key,'attempt_seconds':perf_counter()-before}
                source_seconds+=audit['attempt_seconds'];sources.append(audit);source_stream.write(json.dumps(audit,default=serializable,allow_nan=False)+'\n')
            for seed in plan['split_seeds']:
                halves={};errors={}
                for state,condition in enumerate(case['states']):
                    audit={'donor':case['donor'],'state':condition,'seed':seed,'split_key':'kang|'+case['donor']+'|'+condition}
                    try:
                        halves[state],details=split_cells(case['target_cells'][state],case_id=audit['split_key'],seed=seed)
                        expected=np.stack([np.asarray(m.sum(axis=0)).ravel() for m in case['target_cells'][state]],axis=1)
                        if not np.array_equal(halves[state]['A']+halves[state]['B'],expected):raise ValueError('Split halves must reconstruct all original target counts')
                        audit.update(valid=True,types=details)
                    except (ValueError,FloatingPointError,RuntimeError) as error:
                        errors[state]=type(error).__name__+': '+str(error);audit.update(valid=False,error=errors[state])
                    splits.append(audit);split_stream.write(json.dumps(audit,default=serializable,allow_nan=False)+'\n')
                for p,pc in enumerate(plan['source_pseudocounts']):
                    for input_state,direction in [(0,'forward'),(1,'reverse')]:
                        output_state=1-input_state
                        for in_half,out_half in [('A','B'),('B','A')]:
                            before=perf_counter();key='query'+str(i)+'_p'+str(p)+'_s'+str(seed)+'_d'+str(input_state)+'_'+in_half
                            info={'donor':case['donor'],'seed':seed,'pseudocount':pc,'direction':direction,'input_state':case['states'][input_state],'output_state':case['states'][output_state],
                                'input_half':in_half,'validation_half':out_half,'oracle_query_type_labels_used':True,'validation_counts_enter_fit':False,'array_key':key}
                            probabilities={};audit={}
                            try:
                                if errors:raise RuntimeError('Incomplete query cell splits: '+str(errors))
                                if pc not in models:raise RuntimeError('Source model unavailable; no fallback pairing map')
                                probabilities,common=predict_profiles(models[pc],input_state,halves[input_state][in_half])
                                for name in ['oracle_input_common','paired_half','mismatch_half']:
                                    if name in common:arrays[key+'_'+name]=common[name]
                                audit={'valid':True,'status':'oracle_input_state_predicted'}
                            except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
                                audit={'valid':False,'status':'prediction_exception','error':type(error).__name__+': '+str(error)}
                            attempt={**info,**audit,'attempt_seconds':perf_counter()-before};attempts.append(attempt);attempt_stream.write(json.dumps(attempt,allow_nan=False)+'\n')
                            for k,label in enumerate(case['types']):
                                for method in plan['methods']:
                                    if output_state not in halves or input_state not in halves or errors:
                                        score={'valid':False,'nll_per_read':None,'KL_per_read':None,'status':'query_split_unavailable'}
                                    else:
                                        try:
                                            scored=heldout_score(halves[output_state][out_half][:,k],probabilities[method][:,k] if method in probabilities else None,halves[input_state][in_half][:,k])
                                            score={key:scored[key] for key in ['valid','nll_per_read','KL_per_read','status','validation_UMIs']}
                                        except (ValueError,FloatingPointError) as error:
                                            score={'valid':False,'nll_per_read':None,'KL_per_read':None,'status':'score_exception','error':type(error).__name__+': '+str(error)}
                                    row={**info,'type':label,'method':method,**score};rows.append(row);score_stream.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps({'paired_donor_complete':case['donor'],'score_rows':len(rows),'source_audits':len(sources)}),flush=True)
    summary={**summarize(rows,sources,plan),'actual_score_rows':len(rows),'source_audits':len(sources),'eligible_source_audits':sum(r['eligible'] for r in sources),
        'source_exceptions':sum(r['status']=='source_exception' for r in sources),'query_split_audits':len(splits),'query_split_failures':sum(not r['valid'] for r in splits),
        'prediction_attempts':len(attempts),'prediction_exceptions':sum(not r['valid'] for r in attempts),'score_exceptions':sum(r['status']=='score_exception' for r in rows),'all_original_replays':all(c['all_original_replays'] for c in cases),
        'source_seconds':source_seconds,'prediction_seconds':sum(r['attempt_seconds'] for r in attempts),'seconds':perf_counter()-started,
        'oracle_query_input_type_profiles_required':True,'conditional_fixed_training_panel_only':True,'both_cohorts_previously_development':True,'algorithm_novelty_claim':False}
    write_json(output/'summary.json',summary);write_json(output/'query-cell-audits.json',[{k:c[k] for k in ['donor','states','types','target_cell_audits']} for c in cases]);np.savez_compressed(output/'source-and-predicted-common-effects.npz',**arrays)
    if (len(rows)!=plan['expected_score_rows'] or len(sources)!=plan['expected_source_audits'] or len(splits)!=plan['expected_split_audits'] or len(attempts)!=plan['expected_prediction_attempts']):raise RuntimeError('Complete frozen paired diagnostic coverage required')
    return summary
