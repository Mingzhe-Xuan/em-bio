"""Re-certify physical readouts at unchanged fitted means; never refit or select truth."""
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.models.programwise_rna import ProgramwiseRNA
from emfm.models.programwise_rna.readout import feasible_type_bounds
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.evaluation.coherent_reference_cone.study import aggregate


def recertify_program_point(counts,reference,groups,fit,*,score_tolerance=1e-6,range_tolerance=1e-7):
    started=perf_counter()
    if 'conditional_component_weights' not in fit:return {'converged':False,'status':'no_original_physical_point','parameters_changed':False,'new_fits':0}
    model=ProgramwiseRNA(counts,reference,groups);weights=[np.asarray(w,float) for w in fit['conditional_component_weights']];answer=model.evaluate(weights)
    if len(fit['blocks'])!=len(model.blocks):raise ValueError('Every original program block required')
    if abs(answer['negative_log_score_per_read']-fit['negative_log_score_per_read'])>1e-9 or not np.allclose(answer['weights'],fit['weights'],atol=1e-10,rtol=0):raise ValueError('Original fitted probabilities/fractions must replay')
    records=[];lower=np.zeros(model.types);upper=np.zeros(model.types);oracles=True
    for block,w,old in zip(model.blocks,weights,fit['blocks']):
        if block['group']!=old['group']:raise ValueError('Original program order required')
        mass=block['observed_fraction']
        if abs(mass-old['observed_fraction'])>1e-12:raise ValueError('Original observed program mass required')
        if not mass:records.append({'group':block['group'],'zero_RNA_contribution':True});continue
        cert=feasible_type_bounds(block['reference'],w,model.counts[block['gene_mask']]>0,types=model.types,templates=model.templates,tolerance=range_tolerance)
        records.append({'group':block['group'],'observed_fraction':mass,'legacy_identification':old['identification'],'certificate':cert})
        if 'types' not in cert:oracles=False;upper+=mass;continue
        lower+=mass*np.array([t['lower'] for t in cert['types']]);upper+=mass*np.array([t['upper'] for t in cert['types']])
    widths=upper-lower;old_inner=all(r['fit']['converged'] for r in fit['blocks'])
    passed=bool(oracles and old_inner and answer['global_convex_gap_per_read']<=score_tolerance and np.max(widths)<=range_tolerance)
    return {'converged':passed,'status':'physical_point_readout_certified' if passed else 'physical_point_still_uncertified',
        'weights':np.asarray(fit['weights']),'legacy_converged':fit['converged'],'legacy_status':fit['status'],'RNA_lower_bounds':lower,'RNA_upper_bounds':upper,'RNA_range_widths':widths,
        'all_original_inner_convergence_gates':old_inner,'global_convex_gap_per_read':answer['global_convex_gap_per_read'],'score_tolerance':score_tolerance,
        'RNA_range_tolerance':range_tolerance,'blocks':records,'new_fits':0,'parameters_changed':False,
        'all_original_fractions_replayed':True,'seconds':perf_counter()-started,'population_global_identification_claim':False,'statistical_confidence_coverage_claim':False}


def replay_biological_readouts(cases,plan,output,*,source_arrays,parent_fits,parent_predictions):
    output=Path(output);started=perf_counter();rows=[{**r,'inherited_original_row':True} for r in parent_predictions];seen={(r['dataset'],r['case_id'],r['method']) for r in rows};count=0;replays=[]
    expected={(c['dataset'],c['case_id'],m) for c in cases for m in plan['methods']}
    if len(cases)!=plan['expected_pools'] or seen!=expected or len(seen)!=len(rows):raise ValueError('All original unique prediction rows required')
    lookup={(r['dataset'],r['case_id'],r['method']):r for r in parent_predictions}
    with gzip.open(output/'readout-certificates.jsonl.gz','xt',encoding='utf-8') as stream:
        for i,case in enumerate(cases):
            r=source_arrays['case'+str(i)+'_reference']
            if not np.allclose(r,case['reference'],atol=1e-14,rtol=0):raise ValueError('Saved original source reference must replay')
            for method in plan['readout_methods']:
                old=lookup[case['dataset'],case['case_id'],method];fit=parent_fits[case['dataset'],case['case_id'],method]['fit'];key='common' if 'common' in method else 'random' if 'random' in method else 'type'
                if not np.array_equal(old['UMI_source_truth'],case['truth']):raise ValueError('Original evaluation target required')
                prediction=fit.get('weights');reported=old.get('prediction')
                same=(prediction is None and reported is None) or (prediction is not None and reported is not None and np.allclose(prediction,reported,atol=1e-12,rtol=0))
                replays.append(same)
                if not same:raise ValueError('Every original reported prediction must replay')
                before=perf_counter()
                try:cert=recertify_program_point(case['observed'],r,source_arrays['case'+str(i)+'_'+key],fit,score_tolerance=plan['fit_settings']['score_tolerance'],range_tolerance=plan['readout_range_tolerance'])
                except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as exc:cert={'converged':False,'status':'certificate_exception','error':type(exc).__name__+': '+str(exc),'new_fits':0,'parameters_changed':False}
                elapsed=perf_counter()-before;count+=1
                if 'weights' in cert:
                    replay=np.allclose(cert['weights'],old['prediction'],atol=1e-12,rtol=0)
                    if not replay:raise ValueError('Original reported prediction must replay')
                row={**old,'method':method+'_physical_readout','converged':bool(cert['converged']),'status':cert['status'],
                    'attempt_wall_seconds':old['attempt_wall_seconds']+elapsed,'new_fits':0,'parameters_changed':False,'inherited_original_row':False}
                rows.append(row);stream.write(json.dumps({'dataset':case['dataset'],'case_id':case['case_id'],'method':method,'certificate':cert},default=serializable,allow_nan=False)+'\n');stream.flush()
            print(json.dumps({'readout_case_complete':case['case_id'],'point_recertifications':count}),flush=True)
    methods=plan['methods']+[m+'_physical_readout' for m in plan['readout_methods']]
    summary={'metrics':[v for d in plan['datasets'] for v in aggregate(rows,methods,d)],'point_recertifications':count,'new_fits':0,'parameters_changed':False,
        'all_original_predictions_replayed':all(replays),'original_prediction_rows':len(parent_predictions),'prediction_rows':len(rows),'seconds':perf_counter()-started,
        'likelihood_score_tolerance_unchanged':plan['fit_settings']['score_tolerance'],'readout_range_tolerance':plan['readout_range_tolerance'],
        'query_truth_used_for_certification':False,'no_new_benchmark':True}
    with (output/'predictions.jsonl').open('x') as stream:
        for row in rows:stream.write(json.dumps(row,default=serializable,allow_nan=False)+'\n')
    write_json(output/'summary.json',summary);return summary
