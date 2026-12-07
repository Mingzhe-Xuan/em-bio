import contextlib
import io
import tempfile
import unittest
import os
import subprocess
import sys
import numpy as np
from emfm.models.programwise_rna import ProgramwiseRNA,fit_programwise
from emfm.evaluation.programwise_rna.readout_replay import recertify_program_point,replay_biological_readouts
from test_programwise_readout import signatures


class FixedPointReplayTests(unittest.TestCase):
    def test_replay_CLI_requires_Slurm_before_reading_original_inputs(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        args=[sys.executable,'scripts/programwise_rna/replay_readouts.py','--storage-root','missing','--run-id','tiny','--expected-source','x']
        for prefix in ['raw','baseline','kang','baron','pancreas','profile','coherent','program']:args+=['--'+prefix+'-input','missing','--'+prefix+'-status','missing']
        result=subprocess.run(args,env=env,capture_output=True,text=True);self.assertNotEqual(result.returncode,0);self.assertIn('requires Slurm',result.stderr)

    def test_only_certificate_changes_boundary_not_ambiguous_or_failed_inner_fit(self):
        r=signatures().reshape(3,2,2);g=np.zeros(3,int);y=np.array([80000.,10000.,10000.]);old=fit_programwise(ProgramwiseRNA(y,r,g))
        self.assertFalse(old['converged']);new=recertify_program_point(y,r,g,old);self.assertTrue(new['converged'],new)
        np.testing.assert_array_equal(new['weights'],old['weights']);self.assertEqual(new['new_fits'],0);self.assertFalse(new['parameters_changed'])
        changed={**old,'negative_log_score_per_read':old['negative_log_score_per_read']+.001}
        with self.assertRaises(ValueError):recertify_program_point(y,r,g,changed)
        with self.assertRaises(ValueError):recertify_program_point(y,r,g,{**old,'blocks':[]})
        ambiguous=fit_programwise(ProgramwiseRNA(np.array([50000.,25000.,25000.]),r,g));self.assertFalse(recertify_program_point(np.array([50000.,25000.,25000.]),r,g,ambiguous)['converged'])
        inner_failed={**old,'blocks':[{**b,'fit':{**b['fit'],'converged':False}} for b in old['blocks']]};self.assertFalse(recertify_program_point(y,r,g,inner_failed)['converged'])

    def test_full_original_rows_and_predictions_retained_with_no_truth_certification(self):
        r=signatures().reshape(3,2,2);g=np.zeros(3,int);y=np.array([80000.,10000.,10000.]);old=fit_programwise(ProgramwiseRNA(y,r,g));truth=np.array([.7,.3])
        row={'dataset':'tiny','case_id':'one','method':'rna_type4','donor':'d','prediction':old['weights'].tolist(),'UMI_source_truth':truth.tolist(),'MSE':.09,'converged':old['converged'],'status':old['status'],'attempt_wall_seconds':1.}
        case={'dataset':'tiny','case_id':'one','donor':'d','reference':r,'observed':y,'truth':truth};plan={'expected_pools':1,'datasets':{'tiny':{}},'methods':['rna_type4'],'readout_methods':['rna_type4'],'fit_settings':{'score_tolerance':1e-6},'readout_range_tolerance':1e-7}
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            summary=replay_biological_readouts([case],plan,folder,source_arrays={'case0_reference':r,'case0_type':g},parent_fits={('tiny','one','rna_type4'):{'fit':old}},parent_predictions=[row])
            self.assertEqual(summary['original_prediction_rows'],1);self.assertEqual(summary['prediction_rows'],2);self.assertEqual(summary['new_fits'],0)
            self.assertTrue(summary['all_original_predictions_replayed']);self.assertFalse(summary['query_truth_used_for_certification'])


if __name__=='__main__':unittest.main()
