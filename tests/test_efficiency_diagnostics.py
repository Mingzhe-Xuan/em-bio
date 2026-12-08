import copy,unittest
from emfm.evaluation.efficiency.diagnostics import check_coverage,check_runtime_modes


class DiagnosticGateTests(unittest.TestCase):
    def fixture(self):
        workloads=[dict(dataset='kang',fold='first'),dict(dataset='baron',fold='human1')]
        methods=['shared_count4','blade-source-panel-rna'];batches=[]
        for method in methods:
            stochastic=method.startswith('blade')
            config=dict(diagnostic_only=True,diagnostic_mode='warm',workloads=workloads,methods=[method],explicit_blade_stochastic_profile=stochastic)
            rows=[dict(method=method,dataset=w['dataset'],fold=w['fold'],mode='warm',process={'complete':True},accepted=True,
                replay=dict(prediction_replay_passed=not stochastic,stochastic_contract_and_RNA_readout_verified=stochastic,original_qualified=True)) for w in workloads]
            batches.append(([method],config,rows))
        return batches,methods,workloads

    def test_every_fixed_method_and_query_has_complete_prior_validation(self):
        r=check_coverage(*self.fixture());self.assertEqual(r['method_query_pairs'],4);self.assertFalse(r['successful_subset_used'])

    def test_missing_duplicate_or_wrong_scope_cannot_be_skipped(self):
        for mutation in ['missing','duplicate','wrong_scope']:
            batches,methods,workloads=self.fixture()
            if mutation=='missing':batches[0][2].pop()
            elif mutation=='duplicate':batches[0][2].append(copy.deepcopy(batches[0][2][0]))
            else:batches[0][0].append('unknown')
            with self.assertRaises(ValueError):check_coverage(batches,methods,workloads)

    def test_failed_process_numeric_replay_or_selection_blocks_repeated_profiling(self):
        for mutation in ['process','replay','selection']:
            batches,methods,workloads=self.fixture();r=batches[0][2][0]
            if mutation=='process':r['process']['complete']=False
            elif mutation=='replay':r['replay']['prediction_replay_passed']=False
            else:r['replay_error']='Changed selected alpha'
            with self.assertRaises(ValueError):check_coverage(batches,methods,workloads)

    def test_original_unqualified_result_is_explicitly_censored_not_accepted(self):
        batches,methods,workloads=self.fixture();r=batches[0][2][0];r['accepted']=False;r['replay']['original_qualified']=False
        result=check_coverage(batches,methods,workloads);self.assertEqual(result['original_unqualified_pairs_to_remain_censored'],[('shared_count4','kang','first')])
        r['replay']['original_qualified']=True
        with self.assertRaises(ValueError):check_coverage(batches,methods,workloads)

    def test_stochastic_exception_cannot_be_applied_to_other_methods(self):
        batches,methods,workloads=self.fixture();r=batches[0][2][0]
        r['replay']['prediction_replay_passed']=False;r['replay']['stochastic_contract_and_RNA_readout_verified']=True
        batches[0][1]['explicit_blade_stochastic_profile']=True
        with self.assertRaises(ValueError):check_coverage(batches,methods,workloads)

    def test_state_query_adapter_must_match_prior_diagnostic_for_that_family(self):
        with self.assertRaisesRegex(ValueError,'exact State'):
            check_runtime_modes(['state100m|lora'],{}, {'state_query_mode':'original-tokenizer-context'},False)
        check_runtime_modes(['state100m|lora'],{'state_query_mode':'original-tokenizer-context'}, {'state_query_mode':'original-tokenizer-context'},False)
        check_runtime_modes(['emixed-rna'],{}, {'state_query_mode':'original-tokenizer-context'},True)

    def test_blade_profile_contract_cannot_change_after_its_diagnostic(self):
        with self.assertRaisesRegex(ValueError,'exact BLADE'):
            check_runtime_modes(['blade-source-panel-rna'],{}, {},True)
        check_runtime_modes(['blade-source-panel-rna'],{'explicit_blade_stochastic_profile':True},{},True)

    def test_state_refit_contract_is_bound_only_for_its_actual_family(self):
        with self.assertRaisesRegex(ValueError,'exact State LoRA'):
            check_runtime_modes(['state100m|lora'],{}, {},False,True)
        check_runtime_modes(['state100m|lora'],{'explicit_state_lora_stochastic_profile':True},{},False,True)
        check_runtime_modes(['state100m|frozen'],{}, {},False,True)

    def test_state_refit_diagnostic_requires_explicit_mode_and_independent_probe(self):
        workloads=[dict(dataset='kang',fold='first'),dict(dataset='baron',fold='human1')];method='state100m|lora'
        cfg=dict(diagnostic_only=True,diagnostic_mode='warm',workloads=workloads,methods=[method],explicit_state_lora_stochastic_profile=True)
        rows=[dict(method=method,**w,mode='warm',process={'complete':True},accepted=True,
            replay=dict(prediction_replay_passed=False,state_lora_budget_and_native_readout_verified=True,original_independent_refit_probe_verified=True)) for w in workloads]
        self.assertEqual(check_coverage([([method],cfg,rows)],[method],workloads)['method_query_pairs'],2)
        cfg['explicit_state_lora_stochastic_profile']=False
        with self.assertRaises(ValueError):check_coverage([([method],cfg,rows)],[method],workloads)
        cfg['explicit_state_lora_stochastic_profile']=True;rows[0]['replay']['original_independent_refit_probe_verified']=False
        with self.assertRaises(ValueError):check_coverage([([method],cfg,rows)],[method],workloads)


if __name__=='__main__':unittest.main()
