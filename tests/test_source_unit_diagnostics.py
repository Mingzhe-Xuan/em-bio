import os
import subprocess
import sys
import unittest
from emfm.evaluation.source_unit_programs.diagnostics import summarize


class SourceUnitDiagnosticTests(unittest.TestCase):
    def test_source_empty_group_and_bulk_upstream_failures_keep_denominators(self):
        source=[{'geometry':'g0','programs':{'count':{'converged':False,'trials':[
            {'start':'same','EM_fixed_point_passed':True,'all_hard_programs_present':False}]},
            'source_evidence':{'enabled':True,'unit':'technical libraries','types':[
                {'estimated_genes':4,'minimum_weight':.1,'median_weight':.4,'evidence_weight_by_gene':[.1,.2,.6,.9]}]}}}]
        records=[{'method':'primary','fit':{'converged':False,'status':'source_partition_ineligible'}},
                 {'method':'primary','fit':{'converged':False,'status':'failed_stationarity_or_type_rank'}},
                 {'method':'primary','fit':{'converged':True,'status':'passed'}}]
        result=summarize(source,[{'geometry':'g0','validation':{'directions':[]}}],records)
        self.assertEqual(result['source_fit_reasons'],{'all_starts_have_empty_hard_programs':1})
        self.assertEqual(result['bulk_denominators'],{'primary':3});self.assertEqual(result['bulk_qualified'],{'primary':1})
        evidence=result['source_diagnostics'][0]['type_evidence'][0]
        self.assertNotIn('evidence_weight_by_gene',evidence);self.assertEqual(evidence['minimum_weight'],.1)
        self.assertFalse(result['query_method_selection']);self.assertEqual(result['new_fits'],0)

    def test_cli_refuses_real_records_without_slurm(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        run=subprocess.run([sys.executable,'scripts/count_supported_programs/diagnose_units.py',
            '--parents-json','missing','--expected-source','missing','--storage-root','missing','--run-id','missing'],
            env=env,text=True,capture_output=True)
        self.assertNotEqual(run.returncode,0);self.assertIn('requires Slurm',run.stderr)


if __name__=='__main__':unittest.main()
