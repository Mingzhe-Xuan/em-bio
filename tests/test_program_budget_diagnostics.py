import os
import subprocess
import sys
import unittest
from emfm.evaluation.program_budget.diagnostics import summarize


class BudgetDiagnosticsTests(unittest.TestCase):
    def test_preserves_failures_and_separates_outer_bounds_from_witnesses(self):
        rows=[{'dataset':'tiny','method':'m','fit':{'converged':False,'likelihood_converged':True,
               'status':'failed_readout','global_convex_gap_per_read':1e-8,
               'readout':{'converged':False,'maximum_outer_width':.4,'maximum_accepted_witness_difference':0.}}},
              {'dataset':'tiny','method':'m','fit':{'converged':False,'status':'fit_exception'}}]
        summary={'frozen_witnesses':[{'dataset':'tiny','maximum_single_block_RNA_witness_difference':.2}],
                 'posthoc_budget_transfer':[{'dataset':'tiny','outside_entries':3,'total_entries':12,'maximum_violation':.1}]}
        result=summarize(rows,summary);r=result['fit_diagnostics'][0];m=result['mechanisms'][0]
        self.assertEqual(r['cases'],2);self.assertEqual(r['likelihood_qualified'],1)
        self.assertEqual(r['fit_exceptions'],1);self.assertEqual(r['maximum_accepted_witness_difference'],0.)
        self.assertEqual(m['posthoc_budget_violations'],3);self.assertEqual(m['posthoc_budget_entries'],12)
        self.assertEqual(result['new_fits'],0);self.assertFalse(result['method_selection'])
        self.assertFalse(result['outer_bound_failure_alone_proves_ambiguity'])

    def test_real_cli_rejects_without_slurm(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,'scripts/program_budget/diagnose.py']
        for key in ('parent-input','parent-status','parent-manifest-sha','parent-status-sha','parent-source','expected-source','storage-root','run-id'):
            command+=['--'+key,'missing']
        run=subprocess.run(command,env=env,capture_output=True,text=True)
        self.assertNotEqual(run.returncode,0);self.assertIn('requires Slurm',run.stderr)


if __name__=='__main__':unittest.main()
