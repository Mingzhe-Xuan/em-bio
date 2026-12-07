import unittest
import os,subprocess,sys
from emfm.evaluation.measurement_order.diagnostic import diagnose


class DiagnosticTest(unittest.TestCase):
    def test_upstream_and_downstream_failures_have_distinct_denominators(self):
        data=[{'fold':'f','evaluation_ids':['a','b'],'methods':{
            'linear':{'qualified':False,'calibration':{'qualified':False},'queries':[
                {'qualified':False,'reason':'calibration_ineligible','trials':[]} for _ in range(2)]},
            'power':{'qualified':False,'calibration':{'qualified':True},'queries':[
                {'qualified':True,'trials':[]},{'qualified':False,'trials':[
                    {'simplex_first_order_residual':2e-7,'optimizer_success':True},
                    {'simplex_first_order_residual':4e-7,'optimizer_success':True}]}]}}}]
        result=diagnose(data)
        self.assertEqual(result['new_fits'],0);self.assertFalse(result['query_truth_used'])
        linear,power=result['methods']['linear'],result['methods']['power']
        self.assertEqual(linear['upstream_skipped_queries'],2);self.assertEqual(linear['ineligible_calibration_folds'],1)
        self.assertEqual(power['query_attempts'],2);self.assertEqual(power['qualified_queries'],1)
        self.assertEqual(power['failed_queries'][0]['minimum_first_order_residual'],2e-7)
        self.assertEqual(power['failed_queries'][0]['optimizer_successes'],2)

    def test_all_qualified_remains_complete(self):
        result=diagnose([{'fold':'f','evaluation_ids':['x'],'methods':{'power':{
            'qualified':True,'calibration':{'qualified':True},'queries':[{'qualified':True,'trials':[]}]}}}])
        self.assertEqual(result['methods']['power']['qualified_folds'],1)
        self.assertEqual(result['methods']['power']['failed_queries'],[])

    def test_slurm_guard_precedes_parent_read(self):
        env={k:v for k,v in os.environ.items() if k not in ('SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT')}
        cmd=[sys.executable,'scripts/measurement_order/diagnose.py','--input','absent','--status','absent',
             '--expected-parent-source','fake','--expected-source','fake','--storage-root','absent','--run-id','fake']
        r=subprocess.run(cmd,capture_output=True,text=True,env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('require Slurm',r.stderr)
        self.assertNotIn('FileNotFoundError',r.stderr)
