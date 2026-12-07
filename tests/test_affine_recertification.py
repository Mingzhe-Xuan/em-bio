import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from scipy.linalg import block_diag
from emfm.models.affine_reference_cone import AffineReferenceCone
from emfm.evaluation.affine_reference_cone.recertification import sharp_coordinate_bound,recertify_point,replay_native_certificates
from emfm.evaluation.affine_reference_cone.native import run_native_cone
from test_affine_reference_cone import example
from test_affine_cone_studies import native_tiny


class AffineRecertificationTests(unittest.TestCase):
    def test_sharp_gram_bound_contains_all_nonnegative_mass_points(self):
        for scale in [.8,1.,2.]:
            blocks=[scale*np.eye(2),scale*np.eye(2)];bound=sharp_coordinate_bound(blocks)
            self.assertGreaterEqual(bound['coefficient_norm_bound'],1/scale)
            for point in np.random.default_rng(31).dirichlet(np.ones(4),size=100):
                b=point/scale;self.assertLessEqual(np.linalg.norm(b),bound['coefficient_norm_bound'])
        for blocks in [[],[np.array([[1,1],[1,1]])],[np.array([[np.nan]])]]:
            with self.assertRaises(ValueError):sharp_coordinate_bound(blocks)

    def test_tightens_valid_bound_without_changing_point_or_tolerance(self):
        counts,r=example();model=AffineReferenceCone(counts,r);w=np.array([[-.5,1],[.25,.25]])
        b=np.concatenate([q.T@(r[:,k,:]@w[k]) for k,q in enumerate(model.bases)])
        answer=model.evaluate(b);constraint=block_diag(*model.bases);value=5.7e-7/np.linalg.norm(constraint[0]);dual=np.zeros(8);dual[0]=value
        residual=np.linalg.norm(answer['gradient']-(constraint.T@dual-model.mass));old_gap=float(answer['gradient']@b+1+2*residual)
        fit={'span_coordinates':b,'weights':answer['weights'],'negative_log_score_per_read':answer['objective'],'converged':False,'status':'legacy_bound_too_loose',
            'global_objective_error_upper_bound_per_read':old_gap,'identification':model.identification,
            'final_linear_certificate':{'dual_cone_multipliers_sparse':{'length':8,'indices':[0],'values':[value]},'dual_mass_multiplier':-1.,'dual_residual_norm':residual}}
        slices=np.array([[v.start,v.stop] for v in model.slices]);result=recertify_point(counts,model.design,slices,fit)
        self.assertGreater(old_gap,1e-6);self.assertLess(result['sharp_gap'],1e-6);self.assertTrue(result['converged'])
        self.assertFalse(result['parameters_changed']);self.assertEqual(result['tolerance'],1e-6);np.testing.assert_array_equal(result['weights'],fit['weights'])
        self.assertLessEqual(result['objective_lower_bound'],answer['objective']);self.assertFalse(fit['converged'])
        changed={**fit,'weights':np.array([.6,.4])}
        with self.assertRaisesRegex(ValueError,'prediction'):recertify_point(counts,model.design,slices,changed)

    def test_complete_native_replay_preserves_prior_available_predictions(self):
        task,groups,plan,metadata=native_tiny()
        with tempfile.TemporaryDirectory() as parent,tempfile.TemporaryDirectory() as output,contextlib.redirect_stdout(io.StringIO()):
            old=run_native_cone([task],'cellbench',metadata,plan,parent,reference_groups={'tiny':groups})
            result=replay_native_certificates([task],'cellbench',metadata,{'tiny':groups},parent,output)
            self.assertEqual(result['new_fits'],0);self.assertFalse(result['parameters_changed']);self.assertEqual(result['certified_points'],4)
            self.assertTrue(result['all_prior_available_predictions_replay']);self.assertEqual(result['prior_prediction_replays'],3)
            for a,b in zip(old['metrics'],result['metrics']):self.assertAlmostEqual(a['RMSE_all_folds'],b['RMSE_all_folds'],places=12)

    def test_actual_replay_requires_Slurm(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,'scripts/affine_reference_cone/recertify_native.py','--dataset','cellbench','--storage-root','missing','--run-id','tiny','--expected-source','x'],env=env,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
