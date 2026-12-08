import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from emfm.evaluation.efficiency.reporting import collect,score_same_query,validate_design


def fixture():
    methods=['shared_count4','state100m|frozen'];folds=[dict(dataset='kang',fold='first',calibration_rows=0,evaluation_rows=1)]
    config=dict(diagnostic_only=False,evaluation_truth_loaded_by_workers=False,serialized_within_same_allocation=True,
        complete_prior_diagnostic_proof=dict(complete_declared_diagnostic_coverage=True,method_query_pairs=2,successful_subset_used=False),
        methods=methods,workloads=folds,unavailable_methods=[])
    settings=dict(datasets=['kang'],cold_repeats=5,warm_repeats=5);rows=[];schedule=[]
    for method in methods:
        for mode,i in [('cold',i) for i in range(5)]+[('warm',0)]:
            keys=dict(method=method,dataset='kang',fold='first',mode=mode,repeat=i);schedule.append(keys.copy())
            labels=['cold_query'] if mode=='cold' else ['warmup_query',*['warm_query_'+str(j) for j in range(1,6)]]
            rows.append(dict(**keys,trial='trial-'+str(len(rows)).zfill(4),accepted=True,
                process=dict(complete=True,exit_code=0,timed_out=False,wall_seconds_including_process_startup=10+i,sampled_process_tree_peak_RSS_bytes=100),
                replay=dict(valid_efficiency_observation=True,prediction_replay_passed=True),
                report=dict(**{k:v for k,v in keys.items() if k!='repeat'},query_truth_loaded=False,whole_original_fold=True,
                    calls=[dict(label=l,qualified=True,new_native_inference_called=True,answer_cache_used=False) for l in labels],
                    stages=[dict(stage=l,wall_seconds=2,complete=True,peak_cuda_allocated_bytes=4,peak_cuda_reserved_bytes=8) for l in labels])))
    return config,rows,schedule,settings


class ReportingTests(unittest.TestCase):
    def test_complete_design_and_missing_duplicate_or_diagnostic_rejected(self):
        cfg,rows,schedule,settings=fixture();self.assertEqual(len(validate_design(cfg,rows,schedule,settings)),12)
        for bad in [rows[:-1],rows[:-1]+rows[:1]]:
            with self.assertRaisesRegex(ValueError,'Complete unique'):validate_design(cfg,bad,schedule,settings)
        cfg['diagnostic_only']=True
        with self.assertRaisesRegex(ValueError,'formal'):validate_design(cfg,rows,schedule,settings)
        cfg,rows,schedule,settings=fixture();cfg['complete_prior_diagnostic_proof']['method_query_pairs']=1
        with self.assertRaisesRegex(ValueError,'prior diagnostic'):validate_design(cfg,rows,schedule,settings)

    def test_query_truth_cache_failed_process_or_missing_proof_cannot_be_accepted(self):
        for part,key,value in [('report','query_truth_loaded',True),('process','exit_code',1),('replay','prediction_replay_passed',False)]:
            cfg,rows,schedule,settings=fixture();rows[0][part][key]=value
            with self.assertRaises(ValueError):validate_design(cfg,rows,schedule,settings)
        cfg,rows,schedule,settings=fixture();rows[-1]['report']['calls'][-1]['answer_cache_used']=True
        with self.assertRaisesRegex(ValueError,'recomputed'):validate_design(cfg,rows,schedule,settings)

    def test_same_query_selected_view_never_query_best_and_identity_strict(self):
        arrays=dict(sample_ids=np.array(['q']),cold_query_prediction__native_inner_selected=np.array([[.4,.6]]))
        arrays['cold_query_prediction__native-inner-selected']=np.array([[.4,.6]])
        arrays['cold_query_prediction__best-by-query']=np.array([[.2,.8]])
        value,readout=score_same_query(arrays,[[.2,.8]],['q'],'state100m|frozen')
        self.assertAlmostEqual(value,.2);self.assertEqual(readout,'native-inner-selected')
        with self.assertRaises(AssertionError):score_same_query(arrays,[[.2,.8]],['other'],'state100m|frozen')

    def test_complete_tables_and_failure_suppress_all_group_medians(self):
        cfg,rows,schedule,settings=fixture();truths={'kang':dict(truth=[[.2,.8]],ids=['q'])}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for row in rows:
                if row['mode']!='cold':continue
                p=root/row['trial']/'worker';p.mkdir(parents=True)
                key='cold_query_prediction__native-inner-selected' if '|' in row['method'] else 'cold_query_prediction'
                np.savez(p/'outputs.npz',**{key:np.array([[.3,.7]]),'sample_ids':np.array(['q'])})
            results,accuracy,_,summary=collect(root,cfg,rows,schedule,settings,truths)
            self.assertEqual(summary['complete_method_workloads'],2);self.assertEqual(len(accuracy),10)
            self.assertEqual(results[0]['cold_full_pipeline_seconds_median'],12)
            self.assertIsNone(results[0]['peak_cuda_reserved_bytes']);self.assertTrue(results[1]['fixed_views_share_full_pipeline_cost'])
            rows[0]['accepted']=False;rows[0]['process']['complete']=False;rows[0]['process']['exit_code']=1
            results,accuracy,_,summary=collect(root,cfg,rows,schedule,settings,truths)
            self.assertEqual(summary['complete_method_workloads'],1);self.assertEqual(len(accuracy),5)
            self.assertIsNone(results[0]['cold_same_query_RMSE_median']);self.assertIsNone(results[0]['warm_query_seconds_median'])
            self.assertEqual(results[0]['invalid_blocks'],1)

    def test_biological_fold_and_randomized_schedule_not_replaceable(self):
        cfg,rows,schedule,settings=fixture();bad=copy.deepcopy(rows);bad[0],bad[1]=bad[1],bad[0]
        with self.assertRaisesRegex(ValueError,'schedule'):validate_design(cfg,bad,schedule,settings)
        cfg['workloads'][0]['evaluation_rows']=2
        with self.assertRaisesRegex(ValueError,'first-fold'):validate_design(cfg,rows,schedule,settings)

    def test_both_fixed_axes_must_be_valid_finite_simplexes(self):
        arrays={'sample_ids':np.array(['q']),'cold_query_prediction':np.array([[.1,.9]])}
        for truth in [[[.1,.1]],[[np.nan,.9]],[[1.1,-.1]]]:
            with self.assertRaisesRegex(ValueError,'simplexes'):score_same_query(arrays,truth,['q'],'m')

    def test_state_refit_report_cannot_waive_other_family_or_missing_optin(self):
        cfg,rows,schedule,settings=fixture();cfg['methods'][1]='state100m|lora';cfg['explicit_state_lora_stochastic_profile']=True
        for r in rows+schedule:
            if r['method']=='state100m|frozen':
                r['method']='state100m|lora'
                if 'report' in r:
                    r['report']['method']='state100m|lora';r['replay']=dict(valid_efficiency_observation=True,prediction_replay_passed=False,
                        state_lora_budget_and_native_readout_verified=True,original_independent_refit_probe_verified=True)
        validate_design(cfg,rows,schedule,settings)
        cfg['explicit_state_lora_stochastic_profile']=False
        with self.assertRaisesRegex(ValueError,'contract proof'):validate_design(cfg,rows,schedule,settings)
        cfg['explicit_state_lora_stochastic_profile']=True;rows[0]['replay']=dict(valid_efficiency_observation=True,prediction_replay_passed=False,
            state_lora_budget_and_native_readout_verified=True,original_independent_refit_probe_verified=True)
        with self.assertRaisesRegex(ValueError,'contract proof'):validate_design(cfg,rows,schedule,settings)


if __name__=='__main__':unittest.main()
