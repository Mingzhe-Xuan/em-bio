"""Cell-disjoint source prediction, retaining all failures and costs."""
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.models.count_context import CountContextSettings,fit_count_context
from emfm.models.source_precision import closed_form_profiles,heldout_score
from emfm.models.type_response_capacity.projection import split_cells
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from .summary import summarize


def run_source_precision(cases,plan,output):
    output=Path(output);started=perf_counter();settings=CountContextSettings(**plan['count_settings']);settings.validate()
    if any((output/n).exists() for n in ['scores.jsonl.gz','source-fits.jsonl','summary.json']):raise FileExistsError('Fresh source-precision output required')
    if len(cases)!=plan['expected_pools'] or len({(c['dataset'],c['case_id']) for c in cases})!=len(cases):raise ValueError('Complete unique frozen cases required')
    for dataset,rule in plan['datasets'].items():
        selected=[c for c in cases if c['dataset']==dataset]
        if len(selected)!=rule['expected_pools'] or len({c['donor'] for c in selected})!=rule['expected_donors']:raise ValueError('Frozen biological units required')
    rows=[];fits=[];splits=[];arrays={};replays=[];fit_seconds=0.;excluded={'expected_counts','type_donor_probabilities','common_log_gene_effect','log_gene_type_factor','log_gene_donor_factor','log_type_donor_exposure','objective_history_per_read'}
    with gzip.open(output/'scores.jsonl.gz','xt',encoding='utf-8') as score_stream,(output/'source-fits.jsonl').open('x') as fit_stream,(output/'cell-split-audits.jsonl').open('x') as split_stream:
        for i,case in enumerate(cases):
            training_donors=case['training_audit']['training_donors'];base={k:case[k] for k in ['dataset','case_id','donor','condition']}
            if case['donor'] in training_donors or len(training_donors)!=len(case['source_cells']):raise ValueError('Aligned query-excluded source groups required')
            replay=bool(case['training_counts_replay_original_reference'])
            for d,groups in enumerate(case['source_cells']):
                for k,value in enumerate(groups):replay &= np.array_equal(np.asarray(value.sum(axis=0)).ravel(),case['training_counts'][d,:,k])
            if not replay:raise ValueError('Frozen source cell/count/reference replay required')
            replays.append(replay)
            for seed in plan['split_seeds']:
                halves={'A':[],'B':[]};split_error=None
                for donor,groups,original_audit in zip(training_donors,case['source_cells'],case['source_cell_audits']):
                    key=case['dataset']+'|'+donor+'|'+case['condition']
                    audit={**base,'source_donor':donor,'split_key':key,'seed':seed,'original_cells':original_audit}
                    try:
                        values,type_audit=split_cells(groups,case_id=key,seed=seed)
                        for half in halves:halves[half].append(values[half])
                        audit.update(valid=True,types=type_audit)
                    except (ValueError,FloatingPointError,RuntimeError) as error:
                        split_error=type(error).__name__+': '+str(error);audit.update(valid=False,error=split_error)
                    splits.append(audit);split_stream.write(json.dumps(audit,default=serializable,allow_nan=False)+'\n')
                for pseudo in plan['source_pseudocounts']:
                    for train_name,validation_name in [('A','B'),('B','A')]:
                        before=perf_counter();key='c'+str(i)+'_s'+str(seed)+'_p'+str(pseudo)+'_'+train_name
                        probabilities={};train=validation=None
                        audit={**base,'seed':seed,'pseudocount':pseudo,'train_half':train_name,'validation_half':validation_name,'array_key':key,
                               'training_donors':training_donors,'selected_gene_positions':case['genes'],'target_pure_type_information_used':False}
                        try:
                            if split_error:raise RuntimeError('Cell split unavailable: '+split_error)
                            train=np.stack(halves[train_name],axis=2);validation=np.stack(halves[validation_name],axis=2)
                            if not np.array_equal(train+validation,np.transpose(case['training_counts'],(1,2,0))):raise ValueError('Split halves must reconstruct all source counts')
                            probabilities=closed_form_profiles(train,pseudocount=pseudo)
                            audit['IPF_attempted']=True
                            fit=fit_count_context(train,pseudocount=pseudo,settings=settings)
                            arrays[key+'_objectives']=np.asarray(fit['objective_history_per_read'])
                            if fit['converged']:probabilities['count_common']=fit['type_donor_probabilities']
                            audit.update({k:v for k,v in fit.items() if k not in excluded})
                        except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
                            audit.update(converged=False,status='source_exception',error=type(error).__name__+': '+str(error))
                        audit.setdefault('IPF_attempted',False);audit['attempt_wall_seconds']=perf_counter()-before;fit_seconds+=audit['attempt_wall_seconds'];fits.append(audit)
                        fit_stream.write(json.dumps(audit,default=serializable,allow_nan=False)+'\n');fit_stream.flush()
                        for d,donor in enumerate(training_donors):
                            for k,label in enumerate(case['types']):
                                for method in plan['methods']:
                                    info={**base,'source_donor':donor,'type':label,'seed':seed,'pseudocount':pseudo,'train_half':train_name,'validation_half':validation_name,'method':method}
                                    if train is None:
                                        score={'valid':False,'status':'source_cells_unavailable','nll_per_read':None,'KL_per_read':None,'unseen_gene_UMI_fraction':None,'supported':{'valid':False,'nll_per_read':None,'KL_per_read':None}}
                                    else:score=heldout_score(validation[:,k,d],probabilities[method][:,k,d] if method in probabilities else None,train[:,k,d],support_count=plan['support_count'])
                                    record={**info,**score};rows.append(record);score_stream.write(json.dumps(record,allow_nan=False)+'\n')
            print(json.dumps({'source_precision_case':case['case_id'],'dataset':case['dataset'],'score_rows':len(rows),'source_records':len(fits)}),flush=True)
    summary={**summarize(rows,fits,plan),'actual_score_rows':len(rows),'source_fit_records':len(fits),'source_IPF_attempts':sum(r['IPF_attempted'] for r in fits),
             'source_IPF_converged':sum(r['converged'] for r in fits),'split_records':len(splits),'split_failures':sum(not r['valid'] for r in splits),
             'source_fit_exceptions':sum(r.get('status')=='source_exception' for r in fits),'all_source_reference_replays':all(replays),
             'source_attempt_seconds':fit_seconds,'seconds':perf_counter()-started,'panel_selection_uses_all_source_cells':True,
             'conditional_fixed_panel_repeatability_only':True,'bulk_compositions_estimated':False,'biological_units':'actual source donors; repeated panels/seeds/halves/types averaged within donor'}
    write_json(output/'summary.json',summary);write_json(output/'source-cell-audits.json',[{k:c[k] for k in ['dataset','case_id','source_cell_audits']} for c in cases])
    np.savez_compressed(output/'IPF-objective-histories.npz',**arrays)
    if len(rows)!=plan['expected_score_rows'] or len(fits)!=plan['expected_source_fits'] or len(splits)!=plan['expected_split_records']:raise RuntimeError('Complete frozen diagnostic coverage required')
    return summary
