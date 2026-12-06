"""Distinguish finite model capacity from predictive selection regret."""
import numpy as np
from emfm.evaluation.program_profile.study import summarize


def _mse(prediction,truth):
    p=np.asarray(prediction,float);t=np.asarray(truth,float)
    if p.shape!=t.shape or p.ndim!=1 or not np.isfinite(p).all() or np.any(p<0) or abs(p.sum()-1)>1e-8:raise ValueError('Aligned finite post-response RNA simplex required')
    return float(np.mean((p-t)**2))


def diagnose_capacity(cases,events,audits,scores,predictions,plan):
    if len(cases)!=plan['expected_pools'] or len({(c['dataset'],c['case_id']) for c in cases})!=len(cases):raise ValueError('All original unique cases required')
    for dataset,rule in plan['datasets'].items():
        selected=[c for c in cases if c['dataset']==dataset]
        if len(selected)!=rule['expected_pools'] or len({c['donor'] for c in selected})!=rule['expected_donors']:raise ValueError('Original case/donor denominators required')
    row_map={(r['dataset'],r['case_id'],r['method']):r for r in predictions}
    if len(row_map)!=len(predictions) or len(predictions)!=plan['expected_parent_prediction_rows']:raise ValueError('Complete unique parent prediction rows required')
    audit_map={(a['dataset'],a['case_id']):a for a in audits};full={}
    for event in events:
        if event['stage']!='full_panel':continue
        key=(event['dataset'],event['case_id'],event['candidate'])
        if key in full:raise ValueError('Duplicate full candidate fit')
        full[key]=event['fit']
    score_map={}
    for r in scores:
        key=(r['dataset'],r['case_id'],r['family'],r['candidate']);score_map.setdefault(key,[]).append(r)
    rows=list(predictions);details=[];checks=[]
    for case in cases:
        key=(case['dataset'],case['case_id']);truth=np.asarray(case['truth'],float)
        if truth.shape!=(len(case['types']),) or not np.isfinite(truth).all() or np.any(truth<0) or abs(truth.sum()-1)>1e-8:raise ValueError('Original normalized RNA target required')
        identity={k:case[k] for k in ('dataset','case_id','donor','condition','types')};source_audit=audit_map[key]
        for method in plan['parent_methods']:
            row=row_map[(*key,method)]
            if row['prediction'] is not None and abs(_mse(row['prediction'],truth)-row['MSE'])>1e-12:raise ValueError('Original target/prediction MSE replay failed')
        for method,event_name in [('raw_free','stable'),('old_log_context','old_log_context'),('program_4','full4')]:
            fit=full.get((*key,event_name));row=row_map[(*key,method)]
            if fit is None or fit['converged']!=row['converged'] or (row['prediction'] is not None and not np.allclose(fit.get('weights'),row['prediction'],rtol=0,atol=1e-8)):raise ValueError('Control full-event replay failed')
        families={};candidate_records=[]
        for family in ['source','random']:
            catalogue=source_audit.get('catalogues',{}).get(family,[]);records=[]
            if not catalogue or catalogue[0]['name']!='stable' or not catalogue[0]['eligible']:raise ValueError('Original stable-containing source catalogue required')
            for candidate in catalogue:
                if not candidate['eligible']:
                    candidate_records.append({'family':family,**candidate,'diagnostic_evaluated':False});continue
                name=candidate['name'];event_name='stable' if name=='stable' else family+'_'+name
                fit=full.get((*key,event_name))
                if fit is None:raise ValueError('Missing declared eligible full candidate')
                count_scores=score_map.get((*key,family,name),[])
                if len(count_scores)!=2 or sorted(r['fold'] for r in count_scores)!=[0,1]:raise ValueError('Missing complete paired gene scores')
                count=sum(r['validation_counts'] for r in count_scores)
                loss=sum(r['loss_sum'] for r in count_scores)/count if count>0 and all(r['loss_sum'] is not None for r in count_scores) else None
                error=_mse(fit['weights'],truth) if fit['converged'] else None
                record={'family':family,'candidate':name,'eligible':True,'full_fit_converged':bool(fit['converged']),'MSE':error,
                    'prediction':fit.get('weights'),'validation_loss_per_count':loss,'validation_counts':count,'oracle_uses_query_truth':True}
                records.append(record);candidate_records.append(record)
            families[family]=records
        fixed=full.get((*key,'full4'))
        if fixed is None:raise ValueError('Frozen full-four fit required')
        fixed_record={'candidate':'full4','full_fit_converged':bool(fixed['converged']),'MSE':_mse(fixed['weights'],truth) if fixed['converged'] else None,'prediction':fixed.get('weights')}
        chosen={}
        for method,candidates in [('source_local_oracle',families['source']),('random_local_oracle',families['random']),('source_plus_full_oracle',families['source']+[fixed_record])]:
            complete=bool(candidates) and all(c['full_fit_converged'] for c in candidates)
            selected=min(candidates,key=lambda r:r['MSE']) if complete else None
            record={**identity,'method':method,'converged':complete,'status':'complete_truth_using_finite_family' if complete else 'incomplete_finite_family',
                'prediction':selected['prediction'] if selected else None,'MSE':selected['MSE'] if selected else None,'UMI_source_truth':truth,
                'selected_candidate':selected['candidate'] if selected else None,'oracle_uses_query_truth':True,'inference_method':False,'attempt_wall_seconds':0.}
            rows.append(record);chosen[method]=record
        local_checks=[]
        for oracle,methods in [('source_local_oracle',['raw_free','localized_cv','localized_in_sample']),('random_local_oracle',['raw_free','random_localized_cv','random_localized_in_sample'])]:
            for method in methods:
                a,b=chosen[oracle],row_map[(*key,method)]
                if a['converged'] and b['converged'] and b['MSE'] is not None:local_checks.append(a['MSE']<=b['MSE']+1e-12)
        if chosen['source_plus_full_oracle']['converged']:
            local_checks.append(chosen['source_plus_full_oracle']['MSE']<=chosen['source_local_oracle']['MSE']+1e-12)
            local_checks.append(chosen['source_plus_full_oracle']['MSE']<=row_map[(*key,'program_4')]['MSE']+1e-12)
        if not all(local_checks):raise ValueError('Finite-family oracle lower-bound ordering violated')
        checks.extend(local_checks)
        regrets={}
        for family,oracle,method in [('source','source_local_oracle','localized_cv'),('random','random_local_oracle','random_localized_cv')]:
            selected=row_map[(*key,method)];oracle_row=chosen[oracle]
            regrets[family]={'selected_candidate':selected.get('selected_candidate'),'oracle_candidate':oracle_row['selected_candidate'],
                'selected_MSE':selected['MSE'],'oracle_MSE':oracle_row['MSE'],
                'fraction_MSE_regret':selected['MSE']-oracle_row['MSE'] if selected['MSE'] is not None and oracle_row['MSE'] is not None else None}
        details.append({**identity,'candidate_errors_and_predictive_scores':candidate_records,'oracle_choices':chosen,'selection_regret':regrets,'lower_bound_orderings_valid':all(local_checks)})
    oracle_names=['source_local_oracle','random_local_oracle','source_plus_full_oracle'];metrics=[];capacity=[]
    for oracle in oracle_names:
        settings={**plan,'methods':plan['parent_methods']+oracle_names,'primary_method':oracle,'controls':plan['capacity_controls']}
        result=summarize(rows,settings)
        if not metrics:metrics=result['metrics']
        for g in result['development_gates']:
            check={k:v for k,v in g.items() if k not in ('passes_development_gate','primary_method')}
            capacity.append({**check,'oracle_method':oracle,'passes_capacity_threshold':g['passes_development_gate'],'diagnostic_only':True,'actual_inference_gate_rescued':False})
    return {'summary':{'original_cases':len(cases),'parent_prediction_rows':len(predictions),'oracle_rows':3*len(cases),'all_lower_bound_orderings_validated':all(checks),
        'query_truth_used_for_diagnostic_only':True,'changes_to_original_primary':False,'new_fit_calls':0,'new_dataset_or_benchmark':False,
        'both_cohorts_development':True,'metrics':metrics,'capacity_checks':capacity},'case_diagnostics':details,'all_rows':rows}
