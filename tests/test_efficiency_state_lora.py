import copy,unittest
import numpy as np
from emfm.evaluation.efficiency.state_lora import BUDGET,validate_probe,validate_selection,validate_refit,input_digests


def selection_fixture():
    choices=[dict(steps=0,adapter_learning_rate=None,head_learning_rate=None,validation_macro_mse=.2)]
    choices += [dict(steps=step,adapter_learning_rate=rate,head_learning_rate=head,validation_macro_mse=.3+i*.0001)
        for i,(rate,head,step) in enumerate((r,h,s) for r in BUDGET['adapter_learning_rates'] for h in BUDGET['head_learning_rates'] for s in BUDGET['steps'])]
    ridges=[dict(alpha=a,validation_macro_mse=.1+i*.01) for i,a in enumerate(BUDGET['ridge_alphas'])]
    return dict(choices=choices,ridge_choices=ridges,selected=choices[0].copy(),selected_ridge_alpha=.01)


def probe_fixture():
    row=dict(repeat=0,initial_adapter_sha256={'a':'a'*64},cpu_rng_before_fit_sha256='b'*64,
        cuda_rng_before_fit_sha256=['c'*64],native_input_array_sha256={'token_ids':'d'*64},original_native_feature_sha256='e'*64,
        audit=dict(candidate_checkpoints=37,frozen_base_versions_unchanged=True,checkpoint_replay_verified=True,evaluation_truth_loaded=False,
            checkpoint_replay_scope='outer-query',query_predictions_written=True))
    return dict(model='state100m',case_index=0,query_truth_loaded=False,original37_budget_unchanged=True,
        cached_original_native_inputs_and_features=True,original_fresh_model_lifecycle=True,repeated_initial_adapters_byte_identical=True,
        repeated_prediction_maximum_difference=.01,results=[row,{**copy.deepcopy(row),'repeat':1}])


def fixture(mode='warm'):
    selected=selection_fixture();proof=validate_probe(probe_fixture(),'state100m',atol=1e-4)
    evidence=dict(budget_sha256='b'*64,scientific_files_sha256={'core':'a'*64},native_input_sha256={'full':'d'*64},
        source_roles={'inner_training':['a'],'inner_validation':['b'],'final_training':['a','b'],'evaluation':['q']})
    expected=dict(qualified=True,sample_ids=['q'],predictions={'native-inner-selected':np.array([[.2,.8]]),'native-frozen-ridge':np.array([[.3,.7]])},
        selection=copy.deepcopy(selected),state_lora_probe=proof,original_case_index=0,**evidence)
    audit=dict(**copy.deepcopy(evidence),budget=copy.deepcopy(BUDGET),initial_adapter_sha256=proof['initial_adapter_sha256'],
        adaptation_audit=copy.deepcopy(probe_fixture()['results'][0]['audit']))
    labels=['cold_query'] if mode=='cold' else ['cold_query','warmup_query',*['warm_query_'+str(i) for i in range(1,6)]]
    report=dict(method='state100m|lora',query_truth_loaded=False,whole_original_fold=True,state_warm_query_mode='original-tokenizer-context',
        state_lora_budget_audit=audit,original_case_index=0,
        native_model_loading=dict(strict_state_dict_loaded=True,checkpoint_protein_table_matches_dictionary_exactly=True,precision='torch.bfloat16'),mode=mode,
        calls=[dict(label=l,qualified=True,new_native_inference_called=True,answer_cache_used=False) for l in labels],
        state_warm_context_audits=[dict(query_tokens_fresh_and_exactly_replayed=True,cached_tokens_used_for_forward=False,GPU_forward_on_source_only_batches=False) for _ in range(6)] if mode=='warm' else [])
    arrays={'sample_ids':np.array(['q']),'cold_query_prediction__native-frozen-ridge':np.array([[.3,.7]]),
        **{l+'_prediction__native-inner-selected':np.array([[.25,.75]]) for l in labels}}
    return report,arrays,expected,selected


class StateLoRAContractTests(unittest.TestCase):
    def test_fixed_checkpoint_replay_is_strict_while_independent_refit_is_labeled(self):
        for mode in ['cold','warm']:
            r=validate_refit(*fixture(mode),atol=1e-4,rtol=1e-4)
            self.assertFalse(r['prediction_replay_passed']);self.assertTrue(r['state_lora_budget_and_native_readout_verified'])
            self.assertAlmostEqual(r['maximum_absolute_differences_from_original']['cold_query'],.05)

    def test_probe_requires_both_identical_inputs_initializers_and_rng(self):
        for key in ['initial_adapter_sha256','cpu_rng_before_fit_sha256','cuda_rng_before_fit_sha256','native_input_array_sha256','original_native_feature_sha256']:
            s=probe_fixture();s['results'][1][key]='changed'
            with self.assertRaises(ValueError):validate_probe(s,'state100m',atol=1e-4)
        s=probe_fixture();s['repeated_prediction_maximum_difference']=0
        with self.assertRaisesRegex(ValueError,'variation'):validate_probe(s,'state100m',atol=1e-4)

    def test_no_budget_reduction_missing_grid_or_false_winner(self):
        for mutation in ['budget','grid','winner','ridge']:
            s=selection_fixture();b=copy.deepcopy(BUDGET)
            if mutation=='budget':b['rank']=4
            elif mutation=='grid':s['choices'].pop()
            elif mutation=='winner':s['selected']=s['choices'][1].copy()
            else:s['selected_ridge_alpha']=1000
            with self.assertRaises(ValueError):validate_selection(s,b)

    def test_new_winner_must_follow_same_source_only_rule_and_is_recorded(self):
        report,arrays,expected,s=fixture();s['choices'][1]['validation_macro_mse']=.01;s['selected']=s['choices'][1].copy()
        r=validate_refit(report,arrays,expected,s,atol=1e-4,rtol=1e-4)
        self.assertTrue(r['same_source_only_selection_rule_verified']);self.assertFalse(r['original_discrete_selection_replayed'])

    def test_wrong_model_truth_cache_input_source_role_or_initializer_rejected(self):
        for mutation in ['model','truth','cached','input','source','roles','initial']:
            r,a,e,s=fixture()
            if mutation=='model':r['method']='geneformer-v1|pseudo'
            elif mutation=='truth':r['query_truth_loaded']=True
            elif mutation=='cached':r['calls'][-1]['answer_cache_used']=True
            else:
                key={'input':'native_input_sha256','source':'scientific_files_sha256','roles':'source_roles','initial':'initial_adapter_sha256'}[mutation]
                r['state_lora_budget_audit'][key]={}
            with self.assertRaises(ValueError):validate_refit(r,a,e,s,atol=1e-4,rtol=1e-4)

    def test_every_warm_prediction_must_match_its_fixed_checkpoint(self):
        r,a,e,s=fixture();a['warm_query_3_prediction__native-inner-selected']=np.array([[.3,.7]])
        with self.assertRaises(AssertionError):validate_refit(r,a,e,s,atol=1e-4,rtol=1e-4)
        r,a,e,s=fixture();r['calls'].pop()
        with self.assertRaisesRegex(ValueError,'Every scheduled'):validate_refit(r,a,e,s,atol=1e-4,rtol=1e-4)

    def test_unchanged_frozen_diagnostic_and_actual_fresh_tokens_required(self):
        r,a,e,s=fixture();a['cold_query_prediction__native-frozen-ridge']=np.array([[.1,.9]])
        with self.assertRaises(AssertionError):validate_refit(r,a,e,s,atol=1e-4,rtol=1e-4)
        r,a,e,s=fixture();r['state_warm_context_audits'][0]['cached_tokens_used_for_forward']=True
        with self.assertRaisesRegex(ValueError,'freshly'):validate_refit(r,a,e,s,atol=1e-4,rtol=1e-4)

    def test_input_digest_depends_on_actual_token_weights_and_features(self):
        v={'full':np.array([[1.,2.]])};t={k:np.array([[1,2]]) for k in ['token_ids','weights','masks']}
        first=input_digests(v,t);t['weights'][0,0]=3
        self.assertNotEqual(first['weights'],input_digests(v,t)['weights'])
