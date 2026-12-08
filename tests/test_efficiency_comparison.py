import unittest
import numpy as np
from emfm.evaluation.efficiency.comparison import first_original_folds,replay_outputs,selection_signature,summarize_timings


class ComparisonTests(unittest.TestCase):
    def test_fixed_first_fold_not_minimum_score_or_cost(self):
        rows=[dict(dataset='kang',fold='first',RMSE=1),dict(dataset='kang',fold='best',RMSE=0),dict(dataset='baron',fold='human1')]
        self.assertEqual([r['fold'] for r in first_original_folds(rows,['kang','baron'])],['first','human1'])
        with self.assertRaises(ValueError):first_original_folds(rows+rows[:1],['kang','baron'])

    def test_replay_rejects_changed_prediction_or_eligibility_or_ids(self):
        report={'mode':'cold','whole_original_fold':True,'query_truth_loaded':False,
            'calls':[dict(label='cold_query',qualified=True,new_native_inference_called=True,answer_cache_used=False)]}
        arrays={'sample_ids':np.array(['q']),'cold_query_prediction':np.array([[.3,.7]])}
        expected=dict(sample_ids=['q'],qualified=True,predictions={'':[[.3,.7]]})
        self.assertTrue(replay_outputs(report,arrays,expected,atol=1e-7,rtol=0)['valid_efficiency_observation'])
        arrays['cold_query_prediction'][0]=[.4,.6]
        with self.assertRaises(AssertionError):replay_outputs(report,arrays,expected,atol=1e-7,rtol=0)
        arrays['cold_query_prediction'][0]=[.3,.7];expected['qualified']=False
        with self.assertRaisesRegex(ValueError,'eligibility'):replay_outputs(report,arrays,expected,atol=1e-7,rtol=0)
        expected['qualified']=True;arrays['sample_ids']=np.array(['other'])
        with self.assertRaises(AssertionError):replay_outputs(report,arrays,expected,atol=1e-7,rtol=0)

    def test_warm_requires_every_fixed_view_and_five_fresh_answers(self):
        labels=['cold_query','warmup_query',*['warm_query_'+str(i) for i in range(1,6)]]
        report=dict(mode='warm',whole_original_fold=True,query_truth_loaded=False,
            calls=[dict(label=l,qualified=True,new_native_inference_called=True,answer_cache_used=False) for l in labels])
        expected=dict(sample_ids=['q'],qualified=True,predictions={'a':[[.2,.8]],'native-inner-selected':[[.2,.8]]})
        arrays={l+'_prediction__'+v:np.array(p) for l in labels for v,p in expected['predictions'].items()};arrays['sample_ids']=np.array(['q'])
        replay_outputs(report,arrays,expected,atol=0,rtol=0)
        del arrays['warm_query_3_prediction__a']
        with self.assertRaisesRegex(ValueError,'fixed'):replay_outputs(report,arrays,expected,atol=0,rtol=0)
        report['calls'].pop()
        with self.assertRaisesRegex(ValueError,'five'):replay_outputs(report,arrays,expected,atol=0,rtol=0)

    def test_training_score_roundoff_does_not_hide_discrete_selection_change(self):
        a={'selected_ridge_alpha':1,'selected':{'steps':25,'head_learning_rate':1e-4,'training_loss_last_batch':.2,'validation_macro_mse':.1}}
        b={'selected_ridge_alpha':1,'selected':{'steps':25,'head_learning_rate':1e-4,'training_loss_last_batch':.20000001,'validation_macro_mse':.10000001}}
        self.assertEqual(selection_signature(a),selection_signature(b))
        b['selected']['steps']=100;self.assertNotEqual(selection_signature(a),selection_signature(b))

    def test_no_successful_subset_median_or_missing_rss(self):
        rows=[]
        for i in range(5):rows.append(dict(method='m',dataset='kang',fold='first',mode='cold',accepted=True,
            process=dict(wall_seconds_including_process_startup=i+1,sampled_process_tree_peak_RSS_bytes=100)))
        stages=[dict(stage='warm_query_'+str(i),wall_seconds=2,complete=True,peak_cuda_allocated_bytes=4,peak_cuda_reserved_bytes=8) for i in range(1,6)]
        rows.append(dict(method='m',dataset='kang',fold='first',mode='warm',accepted=True,
            process=dict(wall_seconds_including_process_startup=50,sampled_process_tree_peak_RSS_bytes=100),report={'stages':stages}))
        result=summarize_timings(rows)[0];self.assertTrue(result['complete']);self.assertEqual(result['cold_full_pipeline_seconds_median'],3)
        self.assertEqual(result['warm_query_seconds_median'],2);self.assertEqual(result['peak_cuda_reserved_bytes'],8)
        rows[2]['accepted']=False;result=summarize_timings(rows)[0]
        self.assertFalse(result['complete']);self.assertIsNone(result['cold_full_pipeline_seconds_median'])
        rows[2]['accepted']=True;rows[2]['process']['sampled_process_tree_peak_RSS_bytes']=None
        self.assertFalse(summarize_timings(rows)[0]['complete'])


if __name__=='__main__':unittest.main()
