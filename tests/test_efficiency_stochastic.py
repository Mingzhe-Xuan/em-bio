import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from emfm.evaluation.efficiency.stochastic import blade_contract,validate_blade_stochastic,DEFAULTS,SOURCE_SHA,REVISION
from emfm.evaluation.efficiency.comparison import replay_outputs
from emfm.evaluation.external_baselines.readouts import conditional_to_full_rna


class StochasticProfileTests(unittest.TestCase):
    def fixture(self,mode='cold'):
        labels=['cold_query'] if mode=='cold' else ['warmup_query',*['warm_query_'+str(i) for i in range(1,6)]]
        report=dict(method='blade-source-panel-rna',dataset='kang',mode=mode,query_truth_loaded=False,whole_original_fold=True,
            calls=[dict(label=l,qualified=True,new_native_inference_called=True,answer_cache_used=False) for l in labels])
        audit={'retained_genes':20,'source_mean_CPM_retained_fraction':[.4,.7,.9]}
        expected=dict(qualified=True,sample_ids=['query'],predictions={'':np.array([[.1,.4,.5]])},source_mass_audit=audit)
        arrays={'sample_ids':np.array(['query'])};details={}
        for i,label in enumerate(labels):
            conditional=np.array([[.2+i*.001,.3-i*.001,.5]]);raw=conditional_to_full_rna(conditional,audit['source_mean_CPM_retained_fraction'])
            arrays[label+'_native_conditional']=conditional;arrays[label+'_raw']=raw;arrays[label+'_prediction']=raw.copy()
            details[label]={'author':{'revision':REVISION},'native_defaults_preserved':True,'selected_genes':20,
                'source_mean_CPM_retained_fraction':audit['source_mean_CPM_retained_fraction'],
                'timing_native_budget':{'source_sha256':SOURCE_SHA,'defaults':copy.deepcopy(DEFAULTS),'workers':12,
                    'candidate_grid_fits':162,'final_restarts':10,'random_initialization_in_author_parallel_workers':True,'author_algorithm_modified':False}}
        return report,arrays,expected,details

    def test_distinct_stochastic_validation_never_claims_numeric_replay(self):
        args=self.fixture();result=validate_blade_stochastic(*args)
        self.assertTrue(result['valid_efficiency_observation']);self.assertFalse(result['prediction_replay_passed'])
        self.assertFalse(result['exact_numerical_replay_claimed'])
        with self.assertRaises(AssertionError):replay_outputs(*args[:3],atol=1e-4,rtol=1e-4)

    def test_all_warm_native_outputs_required_and_variability_recorded(self):
        report,arrays,expected,details=self.fixture('warm');r=validate_blade_stochastic(report,arrays,expected,details)
        self.assertGreater(r['maximum_within_block_prediction_range'],0)
        self.assertEqual(len(r['maximum_absolute_differences_from_original']),6)
        report['calls'].pop()
        with self.assertRaisesRegex(ValueError,'Every original'):validate_blade_stochastic(report,arrays,expected,details)

    def test_wrong_author_source_or_changed_budget_or_workers_rejected(self):
        for key,value in [('source_sha256','wrong'),('workers',1),('candidate_grid_fits',1),('final_restarts',1)]:
            report,arrays,expected,details=self.fixture();details['cold_query']['timing_native_budget'][key]=value
            with self.assertRaisesRegex(ValueError,'Exact author'):validate_blade_stochastic(report,arrays,expected,details)
        report,arrays,expected,details=self.fixture();details['cold_query']['timing_native_budget']['defaults']['Nrep']=1
        with self.assertRaises(ValueError):validate_blade_stochastic(report,arrays,expected,details)

    def test_wrong_method_truth_visibility_or_qualification_is_not_a_fast_success(self):
        for key,value in [('method','shared_count4'),('query_truth_loaded',True),('whole_original_fold',False)]:
            report,arrays,expected,details=self.fixture();report[key]=value
            with self.assertRaises(ValueError):validate_blade_stochastic(report,arrays,expected,details)
        report,arrays,expected,details=self.fixture();report['calls'][0]['qualified']=False
        with self.assertRaises(ValueError):validate_blade_stochastic(report,arrays,expected,details)

    def test_native_to_full_RNA_transfer_must_exactly_match_independent_source_audit(self):
        report,arrays,expected,details=self.fixture();arrays['cold_query_prediction']=arrays['cold_query_native_conditional'].copy()
        with self.assertRaises(AssertionError):validate_blade_stochastic(report,arrays,expected,details)
        report,arrays,expected,details=self.fixture();details['cold_query']['source_mean_CPM_retained_fraction'][0]=.5
        with self.assertRaises(AssertionError):validate_blade_stochastic(report,arrays,expected,details)

    def test_invalid_simplex_or_substituted_query_cannot_be_accepted(self):
        report,arrays,expected,details=self.fixture();arrays['cold_query_raw'][0,0]=-1
        with self.assertRaises(ValueError):validate_blade_stochastic(report,arrays,expected,details)
        report,arrays,expected,details=self.fixture();arrays['sample_ids']=np.array(['other'])
        with self.assertRaises(AssertionError):validate_blade_stochastic(report,arrays,expected,details)

    def test_no_different_source_can_spoof_a_budget_contract(self):
        spec=json.loads(Path('configs/external-baseline-author-sources-v1.json').read_text())['methods']['blade']
        self.assertEqual(spec['revision'],REVISION)
        self.assertEqual(next(r['sha256'] for r in spec['files'] if r['path']=='Deconvolution/BLADE.py'),SOURCE_SHA)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'Deconvolution';folder.mkdir();(folder/'BLADE.py').write_text('def Framework(): pass\n')
            with self.assertRaisesRegex(ValueError,'Exact unchanged'):blade_contract(tmp,12)


if __name__=='__main__':unittest.main()
