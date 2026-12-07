import os
import subprocess
import sys
import unittest
from emfm.evaluation.count_supported_programs.diagnostics import fit_diagnostic,summarize_source_validation


class CountProgramDiagnosticsTests(unittest.TestCase):
    def test_separates_numerical_and_hard_partition_failures(self):
        numerical={'converged':False,'trials':[{'start':'a','EM_fixed_point_passed':False,
                    'all_hard_programs_present':True,'iterations':2000,'parameter_change':.01}]}
        empty={'converged':False,'trials':[{'EM_fixed_point_passed':True,'all_hard_programs_present':False}]}
        mixed={'converged':False,'trials':numerical['trials']+empty['trials']}
        self.assertEqual(fit_diagnostic(numerical)['reason'],'no_start_passed_EM_fixed_point')
        self.assertEqual(fit_diagnostic(empty)['reason'],'all_starts_have_empty_hard_programs')
        self.assertEqual(fit_diagnostic(mixed)['reason'],'no_start_passed_both_EM_and_hard_partition')
        self.assertEqual(fit_diagnostic({'error':'bad'})['reason'],'source_fit_exception')
        self.assertEqual(fit_diagnostic({})['reason'],'missing_trial_evidence')
        self.assertEqual(fit_diagnostic({'converged':True})['reason'],'qualified')

    def test_preserves_all_directions_unavailable_units_and_score_failures(self):
        rows=[{'geometry':'none','validation':{'directions':[],'split_audit':{'eligible':False}}},
              {'geometry':'two','validation':{'directions':[
                {'direction':'A->B','eligible':False,'training_count_fit':{'converged':False},
                 'scores':{'count':{'eligible':False,'error':'Source count program fit failed'}}},
                {'direction':'B->A','eligible':False,'training_count_fit':{'converged':True},
                 'scores':{'count':{'eligible':False,'error':'Scoring failure'}}}]}}]
        result=summarize_source_validation(rows)
        self.assertEqual(result['source_geometries'],2);self.assertEqual(result['directions'],2)
        self.assertEqual(len(result['unavailable_geometries']),1)
        self.assertEqual(result['qualified_source_fits'],1);self.assertEqual(result['qualified_all_scores'],0)
        self.assertEqual(result['new_fits'],0);self.assertFalse(result['query_method_selection'])
        self.assertFalse(result['source_fit_failure_proves_biological_misspecification'])

    def test_real_cli_requires_slurm_before_data_access(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,'scripts/count_supported_programs/diagnose.py']
        for key in ('parent-input','parent-status','parent-manifest-sha','parent-status-sha',
                    'parent-source','expected-source','storage-root','run-id'):
            command+=['--'+key,'missing']
        run=subprocess.run(command,env=env,capture_output=True,text=True)
        self.assertNotEqual(run.returncode,0);self.assertIn('requires Slurm',run.stderr)


if __name__=='__main__':unittest.main()
