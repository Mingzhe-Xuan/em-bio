import unittest
import importlib.util
import os
from pathlib import Path
import tempfile
import types
from unittest.mock import patch
from emfm.evaluation.coherent_reference_cone.diagnostic import summarize_fit_records


class CoherentDiagnosticTests(unittest.TestCase):
    def test_distinguishes_rank_unmet_gap_and_rejected_proposal_without_truth(self):
        rows=[{'geometry':'g','sample_id':str(i),'method':'shared_affine','fit':{'converged':False,'status':'failed','attempts':[{'fit':{
            'status':'direct_proposal_complete','stationarity':{'theta_gap':.1,'context_gap':2e-6,'context_certificate_valid':True},
            'identification':{'local_type_identified':False},'optimizer_trials':[{'accepted':False,'rejection':'physical constraint'}]}}]}} for i in range(2)]
        out=summarize_fit_records(rows);entry=out['methods']['shared_affine'];self.assertEqual(entry['records'],2);self.assertEqual(entry['qualified'],0)
        self.assertEqual(entry['examples'][0]['attempts'][0]['theta_gap'],.1);self.assertFalse(entry['examples'][0]['attempts'][0]['type_rank']);self.assertFalse(out['query_truth_used'])
        self.assertEqual(out['new_fits'],0);self.assertFalse(out['accuracy_or_full_benchmark_claim'])
        with self.assertRaises(ValueError):summarize_fit_records(rows+rows[:1])

    def test_empty_or_nonfinite_diagnostics_reject(self):
        with self.assertRaises(ValueError):summarize_fit_records([])
        with self.assertRaises(ValueError):summarize_fit_records([{'sample_id':'a','method':'m','fit':{'converged':False,'status':'bad','stationarity':{'theta_gap':float('nan')}}}])

    def test_actual_cli_reservation_satisfies_real_workspace_budget_contract(self):
        from emfm.infrastructure import persistent_workspace as workspace
        spec=importlib.util.spec_from_file_location('coherent_diagnostic_cli','scripts/coherent_reference_cone/diagnose.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        class Reserved(Exception):pass
        allocate=workspace.persistent_task_output
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'workspace.json').write_text('{}');outputs=[]
            def reserve(*args,**kwargs):
                outputs.append(allocate(*args,**kwargs));raise Reserved()
            with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'abc'}),patch('sys.argv',['diagnose','--storage-root',str(root),'--run-id','tiny','--expected-source','abc']),patch.object(workspace,'validated_persistent_root',return_value=root),patch.object(workspace,'_private_directory'),patch.object(workspace,'_uid',return_value=0),patch('shutil.disk_usage',return_value=types.SimpleNamespace(free=2**40)),patch.object(workspace,'persistent_task_output',side_effect=reserve):
                with self.assertRaises(Reserved):module.main()
            self.assertTrue(outputs[0][0].is_dir());self.assertGreaterEqual(outputs[0][1]['scratch_bytes'],64*2**20)


if __name__=='__main__':unittest.main()
