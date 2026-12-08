"""Explicit original-budget State refits with strict fixed-checkpoint inference."""
import hashlib
import re
from pathlib import Path
import numpy as np

MODELS=('state100m','state600m')
BUDGET={'rank':8,'alpha':8,'ridge_alphas':[.01,.1,1,10,100,1000],
    'adapter_learning_rates':[1e-6,1e-5,1e-4],'head_learning_rates':[1e-5,1e-4,1e-3],
    'steps':[1,5,25,100],'include_zero_step':True,'batch_size':8,'gradient_clip':1.,
    'weight_decay':1e-4,'seed':0,'head_learning_rate':1e-4,'training_objective':'unprojected-mse'}


def array_digest(value):
    return hashlib.sha256(np.asarray(value).tobytes(order='C')).hexdigest()


def input_digests(views,tokens):
    return {'full_features':array_digest(views['full']),**{k:array_digest(tokens[k]) for k in ['token_ids','weights','masks']}}


def source_roles(task):
    return {k:np.asarray(task['sample_ids'])[task[k]].tolist() for k in ['inner_training','inner_validation','final_training','evaluation']}


def scientific_files(model):
    if model not in MODELS:raise ValueError('Only original State LoRA models supported')
    return ['src/emfm/models/biological_fm/lora.py','src/emfm/data/biological_fm/native.py',
        'src/emfm/data/biological_fm/cache.py','scripts/biological_fm/lora.py',
        'src/emfm/models/lowrank_adaptation.py','src/emfm/models/proportion_adaptation.py',
        'src/emfm/models/state_token_adaptation.py','src/emfm/models/state_embedding.py',
        'src/emfm/models/deconvolution_baselines.py','configs/state-se'+('100m' if model=='state100m' else '600m')+'-assets.json']


def worker_audit(code,model,initial,task,views,tokens,budget,audit):
    from emfm.data.download import sha256_file
    return {'budget':budget,'budget_sha256':sha256_file(Path(code)/'configs/native-proportion-adaptation-v2.json'),
        'scientific_files_sha256':{name:sha256_file(Path(code)/name) for name in scientific_files(model)},
        'initial_adapter_sha256':{k:array_digest(v.detach().cpu().numpy()) for k,v in initial['weights'].items()},
        'native_input_sha256':input_digests(views,tokens),'source_roles':source_roles(task),'adaptation_audit':audit}


def validate_probe(summary,model,*,atol):
    if (model not in MODELS or summary.get('model')!=model or summary.get('case_index')!=0
            or summary.get('query_truth_loaded') is not False or summary.get('original37_budget_unchanged') is not True
            or summary.get('cached_original_native_inputs_and_features') is not True
            or summary.get('original_fresh_model_lifecycle') is not True
            or summary.get('repeated_initial_adapters_byte_identical') is not True):
        raise ValueError('Exact original-model first-case independent refit probe required')
    rows=summary['results']
    if len(rows)!=2 or [r['repeat'] for r in rows]!=[0,1]:raise ValueError('Both original independent refits required')
    for key in ['initial_adapter_sha256','cpu_rng_before_fit_sha256','cuda_rng_before_fit_sha256',
                'native_input_array_sha256','original_native_feature_sha256']:
        if not rows[0].get(key) or rows[0][key]!=rows[1].get(key):raise ValueError('Identical original refit inputs, initial adapters and CPU/CUDA RNG required')
    for row in rows:
        a=row['audit']
        if (a.get('candidate_checkpoints')!=37 or a.get('frozen_base_versions_unchanged') is not True
                or a.get('checkpoint_replay_verified') is not True or a.get('evaluation_truth_loaded') is not False):
            raise ValueError('Complete original37-candidate probe and checkpoint integrity required')
    difference=summary['repeated_prediction_maximum_difference']
    if not np.isfinite(difference) or difference<=atol:raise ValueError('Observed beyond-threshold original refit variation required')
    initial=rows[0]['initial_adapter_sha256']
    if not isinstance(initial,dict) or not initial or any(not re.fullmatch('[0-9a-f]{64}',v) for v in initial.values()):raise ValueError('Actual original initial adapter fingerprints required')
    return {'model':model,'original_independent_refit_probe_verified':True,'initial_adapter_sha256':initial,
        'observed_repeated_prediction_maximum_difference':difference,'specific_CUDA_kernel_cause_claimed':False}


def validate_selection(selection,budget):
    if any(budget.get(k)!=v for k,v in BUDGET.items()):raise ValueError('Every original State LoRA budget setting required')
    choices=selection['choices'];ridges=selection['ridge_choices']
    expected=[(0,None,None)]+[(step,rate,head) for rate in BUDGET['adapter_learning_rates']
        for head in BUDGET['head_learning_rates'] for step in BUDGET['steps']]
    if ([(r['steps'],r['adapter_learning_rate'],r['head_learning_rate']) for r in choices]!=expected
            or [r['alpha'] for r in ridges]!=BUDGET['ridge_alphas']):
        raise ValueError('All original37 candidates and six ridges in original tie order required')
    if any(not np.isfinite(r['validation_macro_mse']) or r['validation_macro_mse']<0 for r in choices+ridges):
        raise ValueError('All complete finite source-validation scores required')
    if (selection['selected']!=min(choices,key=lambda r:r['validation_macro_mse'])
            or selection['selected_ridge_alpha']!=min(ridges,key=lambda r:r['validation_macro_mse'])['alpha']):
        raise ValueError('Original source-only minimum validation score selection rule required')


def validate_refit(report,arrays,expected,selection,*,atol,rtol):
    method=report.get('method','');model=method.split('|')[0]
    if (method not in [m+'|lora' for m in MODELS] or report.get('query_truth_loaded') is not False
            or report.get('whole_original_fold') is not True or expected['qualified'] is not True
            or report.get('state_warm_query_mode')!='original-tokenizer-context'
            or report.get('original_case_index')!=expected['original_case_index']):
        raise ValueError('Only original query-blind State LoRA refits support this explicit contract')
    proof=expected['state_lora_probe'];audit=report['state_lora_budget_audit']
    if proof.get('model')!=model or proof.get('original_independent_refit_probe_verified') is not True:
        raise ValueError('Independent full original-model refit probe must be verified first')
    for key in ['budget_sha256','scientific_files_sha256','native_input_sha256','source_roles']:
        if audit.get(key)!=expected[key]:raise ValueError('Exact original source, native input and role fingerprints required: '+key)
    if audit.get('initial_adapter_sha256')!=proof['initial_adapter_sha256']:raise ValueError('Original fresh-model initial adapters required')
    validate_selection(selection,audit['budget']);a=audit['adaptation_audit']
    if (a.get('candidate_checkpoints')!=37 or a.get('checkpoint_replay_verified') is not True
            or a.get('frozen_base_versions_unchanged') is not True or a.get('evaluation_truth_loaded') is not False
            or a.get('checkpoint_replay_scope')!='outer-query' or a.get('query_predictions_written') is not True):
        raise ValueError('Full original adaptation and saved-checkpoint replay required')
    loading=report['native_model_loading']
    if (loading.get('strict_state_dict_loaded') is not True or loading.get('checkpoint_protein_table_matches_dictionary_exactly') is not True
            or loading.get('precision')!='torch.bfloat16'):
        raise ValueError('Original strict native weight and protein table loading required')
    np.testing.assert_array_equal(arrays['sample_ids'],expected['sample_ids'])
    calls=report['calls'];labels=[r['label'] for r in calls]
    required=['cold_query'] if report['mode']=='cold' else ['cold_query','warmup_query',*['warm_query_'+str(i) for i in range(1,6)]]
    if labels!=required or not all(r['qualified'] and r['new_native_inference_called'] and r['answer_cache_used'] is False for r in calls):
        raise ValueError('Every scheduled fresh qualified native query required')
    original=np.asarray(expected['predictions']['native-inner-selected']);cold=np.asarray(arrays['cold_query_prediction__native-inner-selected'])
    distances={};warm_errors={}
    for label in labels:
        value=np.asarray(arrays[label+'_prediction__native-inner-selected'])
        if (value.shape!=original.shape or not np.isfinite(value).all() or np.any(value<0)
                or not np.allclose(value.sum(1),1,atol=1e-6,rtol=0)):
            raise ValueError('Complete original finite native RNA simplexes required')
        np.testing.assert_allclose(value,cold,atol=atol,rtol=rtol)
        distances[label]=float(np.max(np.abs(value-original)));warm_errors[label]=float(np.max(np.abs(value-cold)))
    np.testing.assert_allclose(arrays['cold_query_prediction__native-frozen-ridge'],
        expected['predictions']['native-frozen-ridge'],atol=atol,rtol=rtol)
    if report['mode']=='warm':
        contexts=report['state_warm_context_audits']
        if len(contexts)!=6 or not all(c['query_tokens_fresh_and_exactly_replayed'] is True
                and c['cached_tokens_used_for_forward'] is False and c['GPU_forward_on_source_only_batches'] is False for c in contexts):
            raise ValueError('Every warm native input must be freshly tokenized and forwarded')
    from .comparison import selection_signature
    return {'prediction_replay_passed':False,'exact_independent_training_prediction_replay_claimed':False,
        'state_lora_budget_and_native_readout_verified':True,'original_independent_refit_probe_verified':True,
        'original_qualified':True,'valid_efficiency_observation':True,
        'same_source_only_selection_rule_verified':True,'original_discrete_selection_replayed':selection_signature(selection)==selection_signature(expected['selection']),
        'maximum_absolute_differences_from_original':distances,'fixed_checkpoint_warm_replay_errors':warm_errors,
        'atol':atol,'rtol':rtol,'population_CI_claimed':False}
