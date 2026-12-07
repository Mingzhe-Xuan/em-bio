import contextlib
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from emfm.evaluation.coherent_reference_cone.inputs import complete_group_profiles
from emfm.evaluation.coherent_reference_cone.native import run_native_coherent
from emfm.evaluation.coherent_reference_cone import run_coherent
from emfm.evaluation.coherent_reference_cone.fitting import fit_shared,feasible_reference_start
from emfm.models.coherent_reference_cone import CoherentReferenceCone
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from test_affine_cone_studies import native_tiny
from test_coherent_reference_cone import tiny


def plan():
    return json.loads(Path('configs/deconvolution-coherent-reference-cone-v1.json').read_text())


class CoherentStudyTests(unittest.TestCase):
    def test_shifted_baseline_initialization_contracts_source_only_without_changing_family(self):
        r=np.array([[.85,.05,.05,.05],[.05,.85,.05,.05],[.05,.05,.85,.05],[.05,.05,.05,.85]]).reshape(4,2,2)
        base=r[:,:,0];y=np.rint((base@np.array([.4,.6]))*1e6);model=CoherentReferenceCone(y,base,r)
        rho=np.array([.99,.01])
        with self.assertRaises(ValueError):model.from_reference_coordinates(rho)
        x,audit=feasible_reference_start(model,rho);self.assertLess(audit['source_line_contraction'],1.)
        self.assertFalse(audit['query_counts_or_truth_used']);self.assertGreater(audit['initial_profile_minimum'],0)
        self.assertGreater(model.profiles(x).min(),0)
        x2,unchanged=feasible_reference_start(model,np.array([.5,.5]));self.assertEqual(unchanged['source_line_contraction'],1.)
        np.testing.assert_allclose(model.profiles(x2),base,atol=1e-14)
        p=plan();p['feasible_source_starts']=True
        for method in ['shared_simplex','shared_affine','permuted_simplex','permuted_affine']:
            fit=fit_shared(y,base,r,method,p,'shifted')
            self.assertEqual(len(fit['attempts']),3);self.assertNotEqual(fit['status'],'all_starts_failed')
            self.assertTrue(all(not a['query_counts_or_truth_used'] for a in fit['source_start_audit']))

    def test_ragged_alignment_uses_only_real_complete_groups_and_all_source_base(self):
        task,g,_,_=native_tiny();task={**task,'reference':np.array([0,1,2])}
        r,base,weights,aligned,audit=complete_group_profiles(task,g,.5)
        self.assertEqual(audit['complete_aligned_groups'],['a']);self.assertFalse(audit['duplicate_padding_used_as_alignment'])
        np.testing.assert_array_equal(aligned[:,0,0],r[:,0,0]);np.testing.assert_array_equal(aligned[:,1,0],r[:,1,0])
        model=CoherentReferenceCone(task['counts'][6].toarray().ravel(),base,aligned)
        np.testing.assert_allclose(model.profiles(model.context.anchor),base,atol=1e-14)
        self.assertGreater(float(np.max(np.abs(base[:,0]-aligned[:,0,0]))),.001)

    def test_no_common_group_has_zero_contrast_without_added_data(self):
        task,g,_,_=native_tiny();task={**task,'reference':np.array([0,3])}
        _,base,_,aligned,audit=complete_group_profiles(task,g,.5)
        self.assertEqual(audit['complete_aligned_groups'],[]);self.assertTrue(audit['no_complete_group_fixed_baseline'])
        np.testing.assert_array_equal(aligned[:,:,0],base)

    def test_all_native_fits_calibration_roles_and_checkpoint_basis(self):
        task,g,_,meta=native_tiny();p=plan();p['native_datasets']['cellbench']={'folds':1,'original_pooled_RMSE':0.}
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            result=run_native_coherent([task],'cellbench',meta,p,folder,reference_groups={'tiny':g})
            self.assertTrue(result['pooled_baseline_replay_passed']);self.assertTrue(result['all_independent_relaxation_checks'])
            self.assertEqual(result['unique_count_cases'],4);self.assertTrue(all(n==4 for n in result['fit_attempts'].values()))
            self.assertTrue(all(m['certified_folds']==1 for m in result['metrics']),result['metrics'])
            cal=json.loads((Path(folder)/'calibrations.json').read_text());self.assertTrue(all(r['calibration_ids']==['c0','c1'] for r in cal))
            with np.load(Path(folder)/'reference-geometries.npz') as z:self.assertEqual(z['geometry0_aligned_reference'].shape,(4,2,2))
            with gzip.open(Path(folder)/'fit-traces.jsonl.gz','rt') as f:rows=[json.loads(line) for line in f]
            self.assertEqual(len(rows),4*len(p['native_methods']))

    def test_failed_shared_fit_invalidates_whole_fold_without_dropping_rows(self):
        task,g,_,meta=native_tiny();p=plan();p['native_datasets']['cellbench']={'folds':1,'original_pooled_RMSE':0.}
        with tempfile.TemporaryDirectory() as folder,patch('emfm.evaluation.coherent_reference_cone.native.fit_shared',return_value={'converged':False,'status':'injected_failure'}),contextlib.redirect_stdout(io.StringIO()):
            result=run_native_coherent([task],'cellbench',meta,p,folder,reference_groups={'tiny':g})
            self.assertTrue(all(m['RMSE_all_folds'] is None and m['certified_folds']==0 for m in result['metrics'] if m['method'] in p['shared_methods']))
            self.assertEqual(result['fit_attempts']['shared_affine'],4)

    def test_biological_scoring_never_changes_inference_and_keeps_all_controls(self):
        y,r,_,_=tiny();p=plan();raw=fit_strict_free(TemplateGeneContext(y,r,np.empty((4,0))))
        parents={('tiny','case',m):{'fit':raw,'attempt_wall_seconds':1.} for m in p['controls']}
        case={'dataset':'tiny','case_id':'case','donor':'d','condition':'same','types':['a','b'],'observed':y,'reference':r,'genes':np.arange(4),'parent_free_fit':raw}
        p.update(expected_pools=1,datasets={'tiny':{'expected_pools':1,'expected_donors':1}});p['new_methods']=p['new_methods'][:-1];p['methods']=p['controls']+p['new_methods']
        answers=[]
        for truth in [np.array([.4,.6]),np.array([.1,.9])]:
            with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
                result=run_coherent([{**case,'truth':truth}],p,folder,parent_profile_fits=parents)
                self.assertTrue(result['all_original_control_replays']);self.assertTrue(result['all_independent_relaxation_checks'])
                self.assertEqual(result['new_fit_calls'],len(p['new_methods']))
                rows=[json.loads(line) for line in (Path(folder)/'predictions.jsonl').read_text().splitlines()]
                answers.append(next(r['prediction'] for r in rows if r['method']=='shared_affine'))
        np.testing.assert_array_equal(*answers)

    def test_start_selection_is_deterministic_and_true_Slurm_gates_before_io(self):
        y,r,_,_=tiny();p=plan();one=fit_shared(y,r.mean(axis=2),r,'shared_affine',p,'tiny');two=fit_shared(y,r.mean(axis=2),r,'shared_affine',p,'tiny')
        np.testing.assert_array_equal(one['weights'],two['weights']);self.assertEqual(len(one['attempts']),3)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        for script in ['run.py','run_native.py']:
            args=[sys.executable,'scripts/coherent_reference_cone/'+script,'--storage-root','missing','--run-id','tiny','--expected-source','x']
            if script=='run.py':
                for name in ['raw','baseline','kang','baron','pancreas','profile']:args+=['--'+name+'-input','missing','--'+name+'-status','missing']
            else:args+=['--dataset','cellbench']
            result=subprocess.run(args,env=env,capture_output=True,text=True);self.assertNotEqual(result.returncode,0);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
