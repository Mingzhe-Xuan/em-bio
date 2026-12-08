import copy,os,subprocess,sys,unittest
from emfm.evaluation.reference_uncertainty.collection import check_design


def fixture():
    donors=['a','b','c','d']
    summary={'original_donors':4,'planned_deletions':4,'recorded_deletions':4,'complete_deletions':4,
        'nominal_population_confidence_interval':False,'independent_deletion_replicates_claimed':False,
        'successful_subset_range_produced':False,'whole_original_identity_deleted_from_queries_and_references':True,
        'all_remaining_queries_refitted':True,'all_donor_conditions_paired':True,
        'complete_deletion_delta_MSE_range':[-.1,.1],'complete_deletion_delta_RMSE_range':[-.2,.2]}
    rows=[{'omitted':d,'remaining_donors':[x for x in donors if x!=d],'reference_program_and_signature_refitted':True,
        'successful_only_score_produced':False,'complete':True,'delta_MSE':-.1,'delta_RMSE':-.2} for d in donors]
    return summary,rows,donors


class ReferenceCollectionTests(unittest.TestCase):
    def test_full_design_or_failure_retained_with_null_full_range(self):
        summary,rows,donors=fixture();self.assertTrue(check_design(summary,rows,donors))
        rows[0].update(complete=False,delta_MSE=None,delta_RMSE=None);summary.update(complete_deletions=3,
            complete_deletion_delta_MSE_range=None,complete_deletion_delta_RMSE_range=None)
        self.assertFalse(check_design(summary,rows,donors))
        summary['complete_deletion_delta_MSE_range']=[-.1,-.01]
        with self.assertRaises(ValueError):check_design(summary,rows,donors)

    def test_missing_duplicate_leaked_identity_or_population_claim_rejected(self):
        summary,rows,donors=fixture()
        for values in [rows[:-1],[rows[0],rows[0],*rows[2:]]]:
            with self.assertRaises(ValueError):check_design(summary,values,donors)
        bad=copy.deepcopy(rows);bad[0]['remaining_donors'][0]='a'
        with self.assertRaises(ValueError):check_design(summary,bad,donors)
        summary['nominal_population_confidence_interval']=True
        with self.assertRaises(ValueError):check_design(summary,rows,donors)

    def test_slurm_gate_precedes_real_parent_loading(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        p=subprocess.run([sys.executable,'scripts/reference_uncertainty/collect.py','--producers','absent','--runs-root','absent',
            '--storage-root','absent','--run-id','tiny','--expected-source','a'*40],env=env,capture_output=True,encoding='utf-8')
        self.assertNotEqual(p.returncode,0);self.assertIn('require Slurm',p.stderr)


if __name__=='__main__':unittest.main()
