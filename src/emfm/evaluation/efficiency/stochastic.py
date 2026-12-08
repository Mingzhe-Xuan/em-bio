"""Explicit BLADE stochastic profiling; strict numerical replay stays separate."""
import ast,hashlib
from pathlib import Path
import numpy as np
from emfm.evaluation.external_baselines.readouts import conditional_to_full_rna

SOURCE_SHA='0bb500c7f3ab66f47928cbdba6c7e831bd882031eb90e3db9c83fee2633e6657'
REVISION='56acec2cbcfc20804187c2a95dc99e3aed0debba'
DEFAULTS={'Alphas':[1,10],'Alpha0s':[.1,1,5],'Kappa0s':[1,.5,.1],'SYs':[1,.3,.5],
          'Nrep':3,'Nrepfinal':10,'fsel':0,'ParallSample':False}


def blade_contract(author_root,workers):
    path=Path(author_root)/'Deconvolution/BLADE.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SOURCE_SHA or workers!=12:
        raise ValueError('Exact unchanged author BLADE source and original12workers required')
    node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='Framework')
    actual={arg.arg:ast.literal_eval(value) for arg,value in zip(node.args.args[-len(node.args.defaults):],node.args.defaults)}
    if any(actual.get(k)!=v for k,v in DEFAULTS.items()):raise ValueError('All original author grid/repetition defaults required')
    return {'source_sha256':SOURCE_SHA,'defaults':DEFAULTS,'workers':workers,'candidate_grid_fits':162,'final_restarts':10,
            'random_initialization_in_author_parallel_workers':True,'author_algorithm_modified':False}


def validate_blade_stochastic(report,arrays,expected,details):
    if (report.get('method')!='blade-source-panel-rna' or report.get('dataset') not in ['kang','baron']
            or report.get('query_truth_loaded') is not False or not report.get('whole_original_fold')
            or expected['qualified'] is not True):
        raise ValueError('Only complete original biological BLADE stochastic profiling is supported')
    labels=['cold_query'] if report['mode']=='cold' else ['warmup_query',*['warm_query_'+str(i) for i in range(1,6)]]
    calls=report['calls']
    if ([r['label'] for r in calls]!=labels or not all(r['qualified'] and r['new_native_inference_called'] and not r['answer_cache_used'] for r in calls)
            or set(details)!=set(labels)):
        raise ValueError('Every original scheduled successful fresh BLADE call required')
    np.testing.assert_array_equal(arrays['sample_ids'],expected['sample_ids'])
    audit=expected['source_mass_audit'];retained=np.asarray(audit['source_mean_CPM_retained_fraction'])
    original=np.asarray(expected['predictions']['']);errors={};values=[]
    for label in labels:
        detail=details[label];contract=detail.get('timing_native_budget',{})
        if (detail.get('author',{}).get('revision')!=REVISION or detail.get('native_defaults_preserved') is not True
                or detail.get('selected_genes')!=audit['retained_genes']
                or contract!={'source_sha256':SOURCE_SHA,'defaults':DEFAULTS,'workers':12,'candidate_grid_fits':162,'final_restarts':10,
                    'random_initialization_in_author_parallel_workers':True,'author_algorithm_modified':False}):
            raise ValueError('Exact author source, budget, native defaults and source-only selected genes required')
        np.testing.assert_allclose(detail['source_mean_CPM_retained_fraction'],retained,atol=1e-14,rtol=0)
        raw=np.asarray(arrays[label+'_raw']);prediction=np.asarray(arrays[label+'_prediction'])
        conditional=np.asarray(arrays[label+'_native_conditional'])
        for q in [raw,prediction,conditional]:
            if q.shape!=original.shape or not np.isfinite(q).all() or np.any(q<0) or not np.allclose(q.sum(1),1,atol=1e-6,rtol=0):
                raise ValueError('Complete finite native and original-panel type simplexes required')
        np.testing.assert_allclose(raw,conditional_to_full_rna(conditional,retained),atol=1e-12,rtol=0)
        np.testing.assert_allclose(prediction,raw,atol=1e-12,rtol=0)
        errors[label]=float(np.max(np.abs(prediction-original)));values.append(prediction)
    return {'prediction_replay_passed':False,'exact_numerical_replay_claimed':False,
        'stochastic_contract_and_RNA_readout_verified':True,'original_qualified':True,
        'valid_efficiency_observation':True,'maximum_absolute_differences_from_original':errors,
        'maximum_within_block_prediction_range':float(np.max(np.ptp(np.stack(values),axis=0))),
        'population_CI_or_accuracy_improvement_claimed':False}
