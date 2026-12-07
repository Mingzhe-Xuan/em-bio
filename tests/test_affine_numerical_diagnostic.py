import os
import subprocess
import sys
import unittest
from emfm.evaluation.affine_reference_cone.diagnostic import inspect_native_trace


class AffineNumericalDiagnosticTests(unittest.TestCase):
    def test_separates_unmet_gap_and_identification_without_accuracy_scoring(self):
        fit={'converged':False,'status':'convex_gap_budget_exhausted','likelihood_certified':False,'identification':{'type_identified':True},
            'global_objective_error_upper_bound_per_read':2e-6,'objective_history_per_read':[5,4.9,4.8],
            'linear_oracle_steps':[{'gap':.01,'dual_residual_norm':1e-12},{'gap':1e-5,'dual_residual_norm':1e-13},{'gap':2e-6,'dual_residual_norm':1e-14}]}
        rows=[{'geometry':'g0','sample_id':'a','method':'affine_cone','fit':fit},
            {'geometry':'g0','sample_id':'b','method':'affine_cone','fit':{'converged':True,'global_objective_error_upper_bound_per_read':1e-8}},
            {'geometry':'g0','sample_id':'a','method':'pooled_squarem','fit':{'converged':True}}]
        result=inspect_native_trace(rows);self.assertEqual(result['trace_rows'],3);self.assertEqual(result['failed_cone_rows'],1)
        failure=result['failures'][0];self.assertTrue(failure['type_identified']);self.assertEqual(failure['linear_oracle_calls'],3)
        self.assertEqual(failure['smallest_oracle_gap'],2e-6);self.assertLess(failure['largest_proper_objective_increment'],0)
        self.assertEqual(result['new_fits'],0);self.assertFalse(result['target_truth_used']);self.assertFalse(result['is_accuracy_comparison'])
        unidentified={**fit,'status':'type_readout_unidentified','likelihood_certified':True,'identification':{'type_identified':False}}
        other=inspect_native_trace([{**rows[0],'fit':unidentified}]);self.assertFalse(other['failures'][0]['type_identified'])

    def test_duplicate_empty_and_uncertified_success_are_rejected(self):
        row={'geometry':'g','sample_id':'a','method':'affine_cone','fit':{'converged':True,'global_objective_error_upper_bound_per_read':1e-8}}
        for rows in [[],[row,row],[{**row,'fit':{'converged':True}}]]:
            with self.assertRaises(ValueError):inspect_native_trace(rows)

    def test_actual_diagnostic_requires_Slurm(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,'scripts/affine_reference_cone/diagnose_native.py','--plan','missing','--storage-root','missing','--run-id','tiny','--expected-source','x'],env=env,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
