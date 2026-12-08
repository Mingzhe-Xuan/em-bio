import copy
import unittest
from emfm.evaluation.efficiency.additional import validate_baseline,COUNTS


def fixture():
    method='bayesprism-full-rna';spec=dict(job_id='1',source='original')
    input_spec=dict(source='input-source',manifest_sha256='input-manifest')
    done=dict(method=method,job_id='1',source_commit='original',input_source='input-source',input_manifest_sha256='input-manifest')
    index=[dict(dataset=d,fold=str(i)) for d,n in COUNTS.items() for i in range(n)]
    folds=[dict(**r,qualified=True) for r in index]
    summary=dict(method=method,metrics=[dict(dataset=d,method=method,folds=n,qualified_folds=n,RMSE=.1) for d,n in COUNTS.items()])
    return method,spec,done,folds,summary,index,input_spec


class AdditionalTests(unittest.TestCase):
    def test_all34_original_fold_identities_and_summary_denominators(self):
        result=validate_baseline(*fixture());self.assertTrue(result['all34_fold_identities_verified']);self.assertEqual(result['qualified_folds'],34)

    def test_missing_or_duplicate_fold_cannot_be_successful_subset(self):
        for duplicate in [False,True]:
            args=list(fixture());args[3]=args[3][:-1]+(args[3][:1] if duplicate else [])
            with self.assertRaisesRegex(ValueError,'original34'):validate_baseline(*args)

    def test_original_failure_requires_null_macro_score_and_full_denominator(self):
        args=fixture();args[3][0]['qualified']=False
        with self.assertRaisesRegex(ValueError,'failed-fold'):validate_baseline(*args)
        args[4]['metrics'][0].update(qualified_folds=15,RMSE=None)
        result=validate_baseline(*args);self.assertEqual(result['qualified_folds'],33);self.assertTrue(result['failed_folds_retained'])

    def test_changed_source_job_input_or_method_rejected(self):
        for key in ['source_commit','job_id','input_source','input_manifest_sha256','method']:
            args=fixture();args[2][key]='changed'
            with self.assertRaisesRegex(ValueError,'declared'):validate_baseline(*args)

    def test_omitted_or_duplicated_dataset_summary_rejected(self):
        args=fixture();args[4]['metrics']=args[4]['metrics'][:-1]
        with self.assertRaisesRegex(ValueError,'four'):validate_baseline(*args)
        args=fixture();args[4]['metrics'][-1]=copy.deepcopy(args[4]['metrics'][0])
        with self.assertRaisesRegex(ValueError,'four'):validate_baseline(*args)

    def test_nonfinite_or_negative_complete_score_rejected(self):
        for value in [float('nan'),float('inf'),-.1]:
            args=fixture();args[4]['metrics'][0]['RMSE']=value
            with self.assertRaisesRegex(ValueError,'summaries'):validate_baseline(*args)
