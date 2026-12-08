from dataclasses import replace
import gzip,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from emfm.evaluation.donor_bootstrap.inputs import InferenceCase,bootstrap_reference
from emfm.evaluation.reference_uncertainty.study import drop_donor,run,complete_range


METHODS=['shared_count4','emixed-rna']


def fixture(conditions=('ctrl','stim')):
    donors=('d0','d1','d2','d3');cases=[]
    for i,donor in enumerate(donors):
        training=tuple(d for d in donors if d!=donor)
        for condition in conditions:
            source=tuple(np.column_stack([np.arange(1,9)*(j+1)+k+1 for j in range(3)]) for k in range(2))
            c=InferenceCase('kang',donor+'|'+condition,donor,condition,('a','b'),np.arange(10,18),training,source,.5,.25)
            cases.append({'inference':c,'truth':np.array([.2,.8]),'original_labels':np.arange(8)%2,
                'original_predictions':{METHODS[0]:np.array([.3,.7]),METHODS[1]:np.array([.4,.6])}})
    settings={'methods':METHODS,'primary_method':METHODS[0],'minimum_training_donors':2,'replay_tolerance':1e-7,
        'datasets':{'kang':{'donors':donors,'conditions_per_donor':len(conditions),'conditions':conditions}},
        'replay_RMSE':{'kang':{METHODS[0]:.1,METHODS[1]:.2}}}
    return cases,settings,donors


def callback(calls,*,fail_omission=None,wrong_anchor=False):
    def fit(context,donors,multiplicity):
        if hasattr(context,'truth'):raise AssertionError('Truth leaked to inference')
        selfcheck=bootstrap_reference(context,donors,multiplicity)
        assert context.query_donor not in selfcheck[3]['source_column_original_identities']
        calls.append((context,tuple(donors),dict(multiplicity)))
        failed=fail_omission is not None and fail_omission not in donors
        q=[.31,.69] if len(donors)==3 else [.3,.7]
        labels=np.arange(8)%2
        if wrong_anchor:labels[0]=labels[1]
        return {'methods':{
            METHODS[0]:{'qualified':not failed,'prediction':None if failed else q,'status':'failed' if failed else 'valid'},
            METHODS[1]:{'qualified':True,'prediction':[.4,.6],'status':'valid'}},
            'count_labels':labels,'source_identity_audit':selfcheck[3]}
    return fit


class ReferenceUncertaintyTests(unittest.TestCase):
    def test_deletion_removes_all_conditions_and_exact_source_columns_without_mutation(self):
        cases,settings,donors=fixture();before=[[x.copy() for x in c['inference'].source_by_type] for c in cases]
        reduced,remaining=drop_donor(cases,donors,'d1')
        self.assertEqual(remaining,('d0','d2','d3'));self.assertEqual(len(reduced),6)
        for row in reduced:
            c=row['inference'];parent=next(v['inference'] for v in cases if v['inference'].case_id==c.case_id)
            self.assertNotIn('d1',c.source_donors);self.assertNotEqual(c.query_donor,'d1')
            self.assertEqual(c.types,parent.types);self.assertIs(c.observed,parent.observed)
            self.assertEqual((c.reference_pseudocount,c.pooled_pseudocount),(.5,.25))
            keep=[j for j,d in enumerate(parent.source_donors) if d!='d1']
            for x,old in zip(c.source_by_type,parent.source_by_type):
                self.assertTrue(np.array_equal(x,old[:,keep]));self.assertFalse(x.flags.writeable)
        for old,row in zip(before,cases):
            for a,b in zip(old,row['inference'].source_by_type):self.assertTrue(np.array_equal(a,b))

    def test_unknown_identity_incomplete_grid_or_unsupported_source_count_is_rejected(self):
        cases,settings,donors=fixture()
        for selected in ['missing','']:
            with self.assertRaises(ValueError):drop_donor(cases,donors,selected)
        with self.assertRaises(ValueError):drop_donor(cases[:-1],donors,'d1')
        reduced,remaining=drop_donor(cases,donors,'d1')
        with self.assertRaisesRegex(ValueError,'minimum distinct'):drop_donor(reduced,remaining,'d2')
        with self.assertRaises(ValueError):drop_donor(cases,donors,'d1',True)

    def test_malformed_raw_source_or_query_identity_leak_rejected_before_deletion(self):
        cases,settings,donors=fixture();c=cases[0]['inference']
        for broken in [replace(c,source_donors=('d0','d1','d2')),
                       replace(c,source_by_type=(c.source_by_type[0][:,:2],c.source_by_type[1]))]:
            values=[{**cases[0],'inference':broken},*cases[1:]]
            with self.assertRaises(ValueError):drop_donor(values,donors,'d3')

    def test_full_refits_and_donor_macro_effects_with_no_nominal_interval_claim(self):
        cases,settings,donors=fixture();calls=[]
        with tempfile.TemporaryDirectory() as directory:
            summary=run(cases,settings,'kang',directory,callback(calls))
            root=Path(directory);rows=json.loads((root/'deletion-results.json').read_text())
            traces=[json.loads(l) for l in gzip.open(root/'query-refit-traces.jsonl.gz','rt',encoding='utf-8')]
        self.assertEqual(len(calls),8+4*6);self.assertEqual(len(traces),len(calls))
        self.assertEqual(summary['complete_deletions'],4);self.assertTrue(summary['every_deletion_favors_primary'])
        self.assertTrue(summary['whole_original_identity_deleted_from_queries_and_references'])
        self.assertFalse(summary['nominal_population_confidence_interval']);self.assertFalse(summary['independent_deletion_replicates_claimed'])
        self.assertFalse(summary['successful_subset_range_produced'])
        self.assertAlmostEqual(summary['original_delta_MSE'],.01-.04)
        for row in rows:
            self.assertAlmostEqual(row['delta_MSE'],.11**2-.2**2)
            self.assertEqual(row['query_conditions'],6)
        for c,ids,m in calls[8:]:
            self.assertEqual(len(ids),3);self.assertEqual(set(c.source_donors),set(ids)-{c.query_donor})
            self.assertEqual(m,{d:1 for d in ids})
        self.assertAlmostEqual(summary['method_prediction_L1_range'][METHODS[0]][1],.02)

    def test_single_fit_failure_kept_and_nulls_entire_range(self):
        cases,settings,donors=fixture();calls=[]
        with tempfile.TemporaryDirectory() as directory:
            summary=run(cases,settings,'kang',directory,callback(calls,fail_omission='d2'))
            rows=json.loads((Path(directory)/'deletion-results.json').read_text())
        self.assertEqual(len(calls),32);self.assertEqual(len(rows),4)
        self.assertEqual(summary['complete_deletions'],3)
        for key in ['complete_deletion_delta_MSE_range','complete_deletion_delta_RMSE_range','every_deletion_favors_primary']:
            self.assertIsNone(summary[key])
        self.assertIsNone(summary['method_prediction_L1_range'][METHODS[0]])
        failed=next(r for r in rows if r['omitted']=='d2')
        self.assertIsNone(failed['RMSE'][METHODS[0]]);self.assertIsNotNone(failed['RMSE'][METHODS[1]])

    def test_anchor_partition_or_macro_failure_stops_before_any_delete_refit(self):
        cases,settings,donors=fixture()
        for partition,wrong_score in [(True,False),(False,True)]:
            settings['replay_RMSE']['kang'][METHODS[0]]=.4 if wrong_score else .1;calls=[]
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError,'all-ones'):
                    run(cases,settings,'kang',directory,callback(calls,wrong_anchor=partition))
                self.assertFalse((Path(directory)/'deletion-results.json').exists())
            self.assertEqual(len(calls),8)

    def test_truth_changes_scores_but_never_inference_arguments(self):
        cases,settings,donors=fixture();calls=[]
        cases=[{**c,'truth':np.array([.21,.79])} for c in cases]
        settings['replay_RMSE']['kang']={METHODS[0]:.09,METHODS[1]:.19}
        with tempfile.TemporaryDirectory() as directory:
            result=run(cases,settings,'kang',directory,callback(calls))
        self.assertAlmostEqual(result['original_delta_MSE'],.09**2-.19**2)
        self.assertTrue(all(not hasattr(c,'truth') for c,_,_ in calls))

    def test_complete_ranges_reject_failed_nonfinite_or_missing_omissions(self):
        self.assertEqual(complete_range([-.2,-.1],2),[-.2,-.1])
        for values,n in [([-.2,None],2),([-.2],2),([float('nan'),-.1],2)]:self.assertIsNone(complete_range(values,n))

    def test_cli_rejects_non_slurm_before_imports_or_reading_inputs(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        args=[sys.executable,'scripts/reference_uncertainty/run.py','--dataset','kang','--layout','absent',
            '--layout-sha256','a'*64,'--archive-cache','absent','--rscript','absent','--storage-root','absent',
            '--expected-source','b'*40,'--run-id','tiny']
        result=subprocess.run(args,env=env,capture_output=True,encoding='utf-8')
        self.assertNotEqual(result.returncode,0);self.assertIn('requires Slurm',result.stderr)
        env['SLURM_JOB_ID']='tiny';env['EMFM_JOB_SOURCE_COMMIT']='c'*40
        result=subprocess.run(args,env=env,capture_output=True,encoding='utf-8')
        self.assertNotEqual(result.returncode,0);self.assertIn('exact submitted source',result.stderr)


if __name__=='__main__':unittest.main()
