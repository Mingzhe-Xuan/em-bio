import contextlib
import copy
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
from emfm.models.gene_context import GeneContextMixture,fit_gene_context,direct_objective
from emfm.models.template_gene_context import TemplateGeneContext,fit_template_gene_context,likelihood_seed
from emfm.models.context_deconvolution import ContextMixture,fit_flat_reference
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.evaluation.template_gene_context import run_template_gene_context

ROOT=Path(__file__).resolve().parents[1]


class TemplateGeneContextTests(unittest.TestCase):
    def model(self,bias=True):
        ref=np.full((8,4),.02);ref[:4]+=.6*np.eye(4);ref[4:]+=.05
        ref/=ref.sum(axis=0)
        basis=np.array([.2,-.3,.1,0,1.,-1.,.4,-.4])[:,None] if bias else np.empty((8,0))
        return TemplateGeneContext([35,40,50,60,10,20,15,25],ref.reshape(8,2,2),basis)

    def test_zero_context_exactly_replays_original_free_family(self):
        model=self.model(False);settings=ProgramFitSettings()
        for solver in ['em','direct']:
            old=fit_flat_reference(ContextMixture(model.counts,model.reference.reshape(8,2,2),[0,0]),solver=solver,settings=settings)
            fit=fit_template_gene_context(model,solver=solver,settings=settings)
            np.testing.assert_array_equal(fit['joint_weights'],old['joint_weights'])
            np.testing.assert_array_equal(fit['weights'],old['weights'])
            self.assertEqual(fit['objective_history_per_read'],old['objective_history_per_read'])
            self.assertEqual(fit['negative_log_score_per_read'],old['negative_log_score_per_read'])

    def test_template_normalization_marginalization_and_joint_MAP_derivatives(self):
        model=self.model();joint=np.array([.1,.2,.3,.4]);beta=np.array([.2]);answer=model.evaluate(joint,beta)
        profile=answer['profile'].reshape(8,2,2);theta=model.type_fractions(joint)
        np.testing.assert_allclose(profile.sum(axis=0),1,atol=1e-14)
        type_profiles=np.sum(profile*joint.reshape(2,2)[None,:,:],axis=2)/theta[None,:]
        np.testing.assert_allclose(type_profiles@theta,answer['probability'],atol=1e-14)
        base=GeneContextMixture(model.counts,model.reference,model.basis)
        allocation=answer['allocation'];value,gradient,hessian=model.Q(beta,allocation)
        original=base.Q(beta,allocation)
        for actual,expected in zip((value,gradient,hessian),original):np.testing.assert_allclose(actual,expected,atol=1e-14)
        h=1e-6
        numeric=(model.Q(beta+h,allocation)[1]-model.Q(beta-h,allocation)[1])/(2*h)
        np.testing.assert_allclose(hessian,-numeric[:,None],atol=2e-10)
        vector=np.r_[joint*1.03,beta];_,derivative=direct_objective(model,vector)
        numeric=np.array([(direct_objective(model,vector+v*h)[0]-direct_objective(model,vector-v*h)[0])/(2*h) for v in np.eye(5)])
        np.testing.assert_allclose(derivative,numeric,atol=5e-10)

    def test_warm_start_defaults_and_validation_preserve_legacy_path(self):
        model=self.model();settings=ProgramFitSettings(max_iterations=2)
        default=fit_gene_context(model,solver='em',settings=settings)
        explicit=fit_gene_context(model,solver='em',settings=settings,initial_weights=np.full(4,.25),initial_coefficients=np.zeros(1))
        np.testing.assert_array_equal(default['weights'],explicit['weights']);self.assertEqual(default['objective_history_per_read'],explicit['objective_history_per_read'])
        weights=np.array([.1,.2,.3,.4]);beta=np.array([.2])
        warm=fit_gene_context(model,solver='em',settings=settings,initial_weights=weights,initial_coefficients=beta)
        self.assertEqual(warm['objective_history_per_read'][0],model.evaluate(weights,beta)['objective'])
        for bad in [[0,.2,.3,.5],[-1,1,1,0],[np.nan,.2,.3,.5],[.1,.2,.3,.5]]:
            with self.assertRaises(ValueError):fit_gene_context(model,solver='em',initial_weights=bad)
        with self.assertRaises(ValueError):fit_gene_context(model,solver='direct',initial_coefficients=[np.nan])

    def test_likelihood_seed_ignores_truth_and_convergence_and_preserves_zero_activation(self):
        parents=[{'fit_id':'a','joint_weights':[[.1,.2],[.3,.4]],'negative_log_score_per_read':2.,'converged':True,'RMSE':0.},
            {'fit_id':'b','joint_weights':[[0.,.2],[.3,.5]],'negative_log_score_per_read':1.,'converged':False,'RMSE':100.}]
        seed,audit=likelihood_seed(parents,types=2,templates=2,floor=1e-8)
        self.assertEqual(audit['source_fit_id'],'b');self.assertFalse(audit['selection_uses_target_truth']);self.assertFalse(audit['selection_filters_convergence'])
        self.assertTrue(np.all(seed>0));self.assertAlmostEqual(seed.sum(),1.)
        with self.assertRaises(ValueError):likelihood_seed(parents,types=2,templates=3,floor=1e-8)

    def test_joint_nonidentification_does_not_imply_type_nonidentification(self):
        reference=np.array([[.8,.2],[.2,.8]])
        within=np.repeat(reference[:,:,None],2,axis=2)
        model=TemplateGeneContext([50,50],within,np.empty((2,0)))
        answer=model.marginal_linearized_rank(np.full(4,.25),np.empty(0))
        self.assertLess(answer['linearized_joint_data_rank'],answer['linearized_joint_parameter_dimension'])
        self.assertTrue(answer['linearized_type_invariant_over_data_nullspace'])
        across=np.stack([reference,reference],axis=1)
        model=TemplateGeneContext([50,50],across,np.empty((2,0)))
        answer=model.marginal_linearized_rank(np.full(4,.25),np.empty(0))
        self.assertFalse(answer['linearized_type_invariant_over_data_nullspace'])
        self.assertTrue(answer['not_global_or_boundary_identification_certificate'])

    def test_GEM_monotonicity_direct_agreement_and_synthetic_type_recovery(self):
        generator=self.model();joint=np.array([.15,.2,.25,.4]);beta=np.array([.3])
        p=generator.evaluate(joint,beta)['probability']
        model=TemplateGeneContext(1e6*p,generator.reference.reshape(8,2,2),generator.basis)
        em=fit_template_gene_context(model,solver='em');direct=fit_template_gene_context(model,solver='direct')
        self.assertTrue(em['converged']);self.assertTrue(direct['converged'])
        self.assertTrue(np.all(np.diff(em['objective_history_per_read'])<=1e-10));self.assertTrue(all(x>=0 for x in em['Q_increments']))
        self.assertAlmostEqual(em['penalized_objective_per_read'],direct['penalized_objective_per_read'],places=9)
        np.testing.assert_allclose(direct['weights'],joint.reshape(2,2).sum(axis=1),atol=1e-5)
        np.testing.assert_allclose(em['weights'],direct['weights'],atol=5e-5)

    def fixture(self,root):
        from test_gene_context import GeneContextTests
        from emfm.data.program_benchmark import paired_training_counts,choose_genes,observed_pool
        counts,metadata,baseline,_,frozen=GeneContextTests().fixture(root)
        plan=json.loads((ROOT/'configs/deconvolution-template-gene-context-v1.json').read_text())
        plan.update(expected_training_donors=2,expected_pools=6,expected_fit_calls=48,expected_prediction_rows=48,expected_imported_free_fits=12,
            minimum_converged_pools=4,required_improved_donors=2,fit_settings=baseline['fit_settings'])
        donors,conditions,labels=[metadata[key].to_numpy() for key in ['ind','stim','cell']];cohort=frozen['cohort'];types=cohort['retained_types'];frozen['free_fits']=[]
        for donor in cohort['donors']:
            training,_=paired_training_counts(counts,donors,conditions,labels,held_out=donor,condition_order=cohort['condition_order'],type_order=types)
            genes,_=choose_genes(training,**baseline['gene_selection'])
            for state,condition in enumerate(cohort['condition_order']):
                raw=training[:,state][:,genes,:]+baseline['reference_pseudocount'];reference=np.transpose(raw/raw.sum(axis=1,keepdims=True),(1,2,0))
                observed,_=observed_pool(counts,[np.flatnonzero((donors==donor)&(conditions==condition)&(labels==label)) for label in types],genes)
                for solver in plan['solvers']:
                    case_id=donor+'|'+condition
                    fit=fit_flat_reference(ContextMixture(observed,reference,[0]*len(types)),solver=solver,settings=ProgramFitSettings(**plan['fit_settings']))
                    frozen['free_fits'].append({**fit,'case_id':case_id,'fit_id':case_id+'|independent_flat|'+solver})
        return counts,metadata,baseline,plan,frozen

    def test_tiny_complete_pipeline_replays_free_and_retains_all_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);counts,metadata,baseline,plan,frozen=self.fixture(root);output=root/'new';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):summary=run_template_gene_context(counts,metadata,baseline,plan,frozen,output)
            self.assertEqual((summary['actual_fits'],summary['prediction_rows'],summary['imported_free_fits']),(48,48,12))
            self.assertTrue(summary['all_free_replays_available']);self.assertEqual(summary['fit_exceptions'],0)
            self.assertGreater(summary['imported_free_fit_seconds'],0)
            audit=json.loads((output/'reference-context-audit.json').read_text())
            self.assertEqual(len(audit),6);self.assertTrue(all(not r['selection_uses_target_truth'] for r in audit))
            failed=root/'failed';failed.mkdir()
            with patch('emfm.evaluation.template_gene_context.study.fit_template_gene_context',side_effect=RuntimeError('controlled failure')),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'Original free replay unavailable'):run_template_gene_context(counts,metadata,baseline,plan,frozen,failed)
            summary=json.loads((failed/'summary.json').read_text())
            self.assertEqual((summary['actual_fits'],summary['prediction_rows'],summary['fit_exceptions']),(48,48,48))
            self.assertFalse(summary['all_free_replays_available']);self.assertFalse((failed/'completed.json').exists())
            with self.assertRaises(FileExistsError):run_template_gene_context(counts,metadata,baseline,plan,frozen,output)

    def test_changed_axis_parent_truth_and_nonSlurm_CLI_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);counts,metadata,baseline,plan,frozen=self.fixture(root)
            altered=copy.deepcopy(frozen);altered['references']['a']['selected_gene_positions']=[999];output=root/'axis';output.mkdir()
            with self.assertRaisesRegex(ValueError,'Original gene axis'):run_template_gene_context(counts,metadata,baseline,plan,altered,output)
            altered=copy.deepcopy(frozen);altered['sampling_cases'][0]['UMI_source_truth']=[.9,.05,.05];output=root/'truth';output.mkdir()
            with self.assertRaisesRegex(ValueError,'Imported free source targets'):run_template_gene_context(counts,metadata,baseline,plan,altered,output)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/template_gene_context/run.py')]
        for prefix in ['raw','baseline','sampling','regression','initialization','capacity','context']:command+=['--'+prefix+('-input' if prefix=='raw' else '-screen'),'absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
