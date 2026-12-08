import copy,os,subprocess,sys,unittest
from emfm.evaluation.reference_uncertainty.collection import check_design,fixed_query_reference_omissions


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
    def test_reference_only_keeps_full_query_cohort_and_uses_own_exact_anchor(self):
        donors=['a','b','c','d'];methods=['ours','base'];anchor=[];deletions=[]
        for donor in donors:
            for condition in ['ctrl','stim']:
                for method in methods:
                    row={'donor':donor,'condition':condition,'method':method,'case_id':donor+'|'+condition,
                        'truth':'[0.5, 0.5]','qualified':'True','MSE':.01 if method=='ours' else .04}
                    anchor.append(row)
                    for omitted in donors:
                        if omitted!=donor:deletions.append({**row,'omitted':omitted,'MSE':.09 if method=='ours' else .04})
        before=copy.deepcopy((anchor,deletions))
        rows=fixed_query_reference_omissions(anchor,deletions,donors,methods)
        self.assertEqual((anchor,deletions),before);self.assertEqual(len(rows),4)
        for row in rows:
            self.assertEqual(row['query_conditions'],8)
            self.assertAlmostEqual(row['method_MSE']['ours'],(.01+3*.09)/4)
            self.assertAlmostEqual(row['delta_MSE'],(.01+3*.09)/4-.04)
        with self.assertRaises(ValueError):fixed_query_reference_omissions(anchor,deletions[:-1],donors,methods)
        deletions[0]['qualified']='False';deletions[0]['MSE']=''
        rows=fixed_query_reference_omissions(anchor,deletions,donors,methods)
        failed=next(r for r in rows if r['omitted_reference_donor']==deletions[0]['omitted'])
        self.assertIsNone(failed['delta_MSE']);self.assertFalse(failed['complete'])

    def test_reference_only_rejects_changed_query_truth_duplicate_rows_or_nonfinite_scores(self):
        donors=['a','b'];methods=['ours','base']
        anchor=[{'donor':d,'condition':'ctrl','method':m,'case_id':d,'truth':'same','qualified':True,'MSE':.01} for d in donors for m in methods]
        refits=[{**r,'omitted':'b' if r['donor']=='a' else 'a'} for r in anchor]
        for column,value in [('case_id','other'),('truth','changed'),('MSE',float('nan'))]:
            broken=copy.deepcopy(refits);broken[0][column]=value
            with self.assertRaises(ValueError):fixed_query_reference_omissions(anchor,broken,donors,methods)
        with self.assertRaises(ValueError):fixed_query_reference_omissions(anchor,[*refits,refits[0]],donors,methods)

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
