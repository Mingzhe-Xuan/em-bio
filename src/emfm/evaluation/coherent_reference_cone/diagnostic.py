"""Scalar failure diagnostics from completed fit records, without truth or refits."""
from collections import Counter
import math


def summarize_fit_records(records):
    if not records:raise ValueError('At least one completed fit record required')
    methods={};seen=set()
    for row in records:
        identity=(row.get('geometry',row.get('dataset')),row.get('sample_id',row.get('case_id')),row['method'])
        if identity in seen:raise ValueError('Duplicate fit records')
        seen.add(identity);fit=row['fit'];method=row['method']
        target=methods.setdefault(method,{'records':0,'qualified':0,'statuses':Counter(),'examples':[]})
        target['records']+=1;target['qualified']+=int(fit['converged']);target['statuses'][fit['status']]+=1
        if fit['converged'] or len(target['examples'])>=8:continue
        attempts=fit.get('attempts',[{'fit':fit}]);details=[]
        for attempt in attempts:
            one=attempt['fit'];st=one.get('stationarity',{});idn=one.get('identification',{});steps=one.get('EM_steps',[])
            last=steps[-1].get('inner',{}) if steps else {};cert=st.get('context_linear_certificate',{})
            details.append({'status':one['status'],'error':one.get('error'),'theta_gap':st.get('theta_gap'),'context_gap':st.get('context_gap'),
                'context_certificate_valid':st.get('context_certificate_valid'),'context_dual_residual':cert.get('dual_residual_norm'),
                'type_rank':idn.get('local_type_identified'),'type_null_effect':idn.get('local_type_nullspace_effect'),
                'proper_objective':one.get('negative_log_score_per_read'),'objective_history_endpoints':one.get('objective_history_per_read',[None])[::max(1,len(one.get('objective_history_per_read',[]))-1)],
                'optimizer_trials':one.get('optimizer_trials',[]),'EM_steps':len(steps),'last_inner_status':last.get('status'),
                'last_inner_gap':last.get('global_objective_error_upper_bound_per_read'),'last_inner_oracle':last.get('linear_oracle_steps',[])[-1:]})
        target['examples'].append({'identity':list(identity),'selected_start':fit.get('selected_start'),'attempts':details})
    for item in methods.values():item['statuses']=dict(item['statuses'])
    def check(value):
        if isinstance(value,float) and not math.isfinite(value):raise ValueError('Finite scalar diagnostics required')
        if isinstance(value,dict):
            for v in value.values():check(v)
        if isinstance(value,list):
            for v in value:check(v)
    check(methods)
    return {'methods':methods,'records':len(records),'new_fits':0,'query_truth_used':False,'accuracy_or_full_benchmark_claim':False}
