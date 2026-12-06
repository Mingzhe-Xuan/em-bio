import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import test_template_gene_context as old_template
from emfm.data.program_benchmark import paired_training_counts,choose_genes
from emfm.models.gene_context import context_bases
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.models.template_gene_context import TemplateGeneContext,fit_template_gene_context
from emfm.models.template_gene_context.ecme import fixed_profile_objective,conditional_mixture_step,fit_strict_free,fit_template_ecme
from emfm.evaluation.template_context_validation.study import own_sign_control,run_template_context_validation

ROOT=Path(__file__).resolve().parents[1]


class StrictTemplateValidationTests(unittest.TestCase):
    def model(self):return old_template.TemplateGeneContextTests().model()

    def test_conditional_normalized_ambient_gradient_and_input_guards(self):
        model=self.model();beta=np.array([.2]);profile,_=model.profiles(beta);raw=np.array([.1,.2,.3,.4])*1.03
        value,gradient=fixed_profile_objective(profile,model.q,raw,.5*model.penalty*.2**2);h=1e-6
        numeric=np.array([(fixed_profile_objective(profile,model.q,raw+v*h)[0]-fixed_profile_objective(profile,model.q,raw-v*h)[0])/(2*h) for v in np.eye(4)])
        np.testing.assert_allclose(gradient,numeric,atol=4e-10)
        self.assertAlmostEqual(value,model.evaluate(raw/raw.sum(),beta)['objective'],places=13)
        for bad in [[0,0,0,0],[-1,1,1,1],[np.nan,1,1,1]]:
            with self.assertRaises(ValueError):fixed_profile_objective(profile,model.q,bad)
        with self.assertRaises(ValueError):conditional_mixture_step(model,[],np.full(4,.25))
        with self.assertRaises(ValueError):conditional_mixture_step(model,beta,[.2,.2,.2,.2])

    def test_convex_certificate_bounds_analytic_optimum_and_same_zero_model(self):
        reference=np.array([[.8,.2],[.2,.8]])[:,:,None];counts=np.array([38.,62.])
        model=TemplateGeneContext(counts,reference,np.empty((2,0)));expected=np.array([.3,.7])
        fit=fit_strict_free(model);optimum=model.evaluate(expected,np.empty(0))['objective']
        self.assertTrue(fit['converged']);self.assertTrue(fit['global_objective_gap_certificate_valid'])
        self.assertLessEqual(fit['free_family_objective_lower_bound_per_read'],optimum+1e-13)
        self.assertGreaterEqual(fit['penalized_objective_per_read']+1e-13,optimum)
        np.testing.assert_allclose(fit['weights'],expected,atol=1e-6)
        old=fit_template_gene_context(model,solver='direct')
        self.assertAlmostEqual(fit['negative_log_score_per_read'],old['negative_log_score_per_read'],places=9)
        np.testing.assert_array_equal(fit_template_ecme(model)['weights'],fit['weights'])

    def test_certificate_overrides_flag_only_with_actual_gap(self):
        model=self.model();beta=np.zeros(1);uniform=np.full(4,.25)
        with patch('emfm.models.template_gene_context.ecme.minimize',return_value=SimpleNamespace(x=uniform,success=True,message='fake success',nit=1,nfev=1)):
            failed=conditional_mixture_step(model,beta,uniform)
        self.assertTrue(failed['optimizer_success']);self.assertFalse(failed['converged'])
        good=conditional_mixture_step(model,beta,uniform)
        with patch('emfm.models.template_gene_context.ecme.minimize',return_value=SimpleNamespace(x=good['weights'],success=False,message='warning',nit=1,nfev=1)):
            warning=conditional_mixture_step(model,beta,uniform)
        self.assertTrue(warning['converged']);self.assertTrue(warning['certificate_overrides_optimizer_flag_explicitly'])
        unchanged=conditional_mixture_step(model,beta,good['weights'])
        self.assertFalse(unchanged['optimizer_called']);self.assertEqual(unchanged['objective_evaluations'],0)

    def test_ECME_monotonic_MAP_direct_agreement_synthetic_recovery_and_costs(self):
        generator=self.model();joint=np.array([.15,.2,.25,.4]);p=generator.evaluate(joint,np.array([.3]))['probability']
        model=TemplateGeneContext(1e6*p,generator.reference.reshape(8,2,2),generator.basis)
        fit=fit_template_ecme(model);direct=fit_template_gene_context(model,solver='direct')
        self.assertTrue(fit['converged']);self.assertTrue(direct['converged'])
        self.assertTrue(np.all(np.diff(fit['objective_history_per_read'])<=1e-10))
        self.assertTrue(all(r['objective']<=r['initial_objective'] for r in fit['inner_mixture_steps']))
        self.assertTrue(all(r['increment']>=0 for r in fit['context_Q_steps']))
        self.assertAlmostEqual(fit['penalized_objective_per_read'],direct['penalized_objective_per_read'],places=9)
        np.testing.assert_allclose(fit['weights'],joint.reshape(2,2).sum(axis=1),atol=2e-5)
        self.assertGreater(fit['inner_solver_calls'],0);self.assertGreater(fit['known_inner_objective_evaluations'],0)
        self.assertEqual(fit['unknown_inner_cost_steps'],0);self.assertFalse(fit['global_optimum_certified'])

    def test_fresh_E_after_conditional_step_and_exception_cost_retention(self):
        model=self.model();uniform=np.full(4,.25);one=ProgramFitSettings(max_iterations=1);step=conditional_mixture_step(model,np.zeros(1),uniform,settings=one)
        expected=model.evaluate(step['weights'],np.zeros(1))['allocation'];stale=model.evaluate(uniform,np.zeros(1))['allocation'];seen=[]
        def inspect(prepared,beta,allocation,settings):
            seen.append(allocation.copy());return beta,{'status':'test_no_update','increment':0.,'Q_evaluations':1}
        with patch('emfm.models.template_gene_context.ecme._Q_step',side_effect=inspect):fit=fit_template_ecme(model,settings=one)
        np.testing.assert_allclose(seen[0],expected,atol=1e-10);self.assertGreater(np.linalg.norm(seen[0]-stale),1e-3)
        with patch('emfm.models.template_gene_context.ecme._Q_step',side_effect=np.linalg.LinAlgError('controlled Q failure')):
            failed=fit_template_ecme(model)
        self.assertFalse(failed['converged']);self.assertEqual(failed['unknown_Q_cost_steps'],1);self.assertEqual(failed['message'],'context_Q_exception')
        with patch('emfm.models.template_gene_context.ecme.conditional_mixture_step',side_effect=RuntimeError('controlled inner failure')):
            failed=fit_template_ecme(model)
        self.assertFalse(failed['converged']);self.assertEqual(failed['unknown_inner_cost_steps'],1)

    def test_own_sign_preserves_ordinary_variances_and_gram(self):
        basis=np.random.default_rng(2).normal(size=(7,3));control=own_sign_control(basis,seed=3)
        np.testing.assert_array_equal(np.sum(control**2,axis=1),np.sum(basis**2,axis=1))
        np.testing.assert_allclose(control.T@control,basis.T@basis,atol=1e-14)
        self.assertGreater(np.linalg.norm(control@control.T-basis@basis.T),1.)

    def fixture(self,root):
        counts,meta,baseline,_,frozen=old_template.TemplateGeneContextTests().fixture(root)
        plan=json.loads((ROOT/'configs/deconvolution-template-context-validation-v1.json').read_text())
        plan.update(expected_training_donors=2,expected_pools=6,expected_fit_calls=36,expected_prediction_rows=36,minimum_converged_pools=4,required_improved_donors=2,fit_settings=baseline['fit_settings'])
        frozen['template_cases']=[{**r,'UMI_source_truth':r['UMI_source_proportions']} for r in frozen['cases']];frozen['template_audits']={}
        frozen['template_fixed_fits']=frozen['free_fits']
        donors,conditions,labels=[meta[key].to_numpy() for key in ['ind','stim','cell']];cohort=frozen['cohort']
        for donor in cohort['donors']:
            training,_=paired_training_counts(counts,donors,conditions,labels,held_out=donor,condition_order=cohort['condition_order'],type_order=cohort['retained_types'])
            genes,_=choose_genes(training,**baseline['gene_selection'])
            for state,condition in enumerate(cohort['condition_order']):
                raw=training[:,state][:,genes,:]+baseline['reference_pseudocount'];reference=np.transpose(raw/raw.sum(axis=1,keepdims=True),(1,2,0))
                bases,_=context_bases(reference,sign_seed=0)
                frozen['template_audits'][donor+'|'+condition]={'selected_gene_positions':genes,'mean_reference':reference.mean(axis=2),'bases':bases}
        return counts,meta,baseline,plan,frozen

    def test_tiny_complete36_pipeline_seed_costs_summaries_and_failure_denominators(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);counts,meta,baseline,plan,frozen=self.fixture(root);output=root/'new';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):summary=run_template_context_validation(counts,meta,baseline,plan,frozen,output)
            self.assertEqual((summary['actual_fits'],summary['prediction_rows'],summary['strict_free_seeds']),(36,36,6));self.assertEqual(summary['fit_exceptions'],0)
            self.assertTrue(summary['all_parent_reference_replays']);self.assertGreater(summary['inner_solver_calls'],0)
            self.assertEqual(len(summary['ECME_direct_agreement']),6)
            self.assertTrue(all(len(r['donors'])==3 and len(r['leave_one_donor_out'])==3 and len(r['per_type_RMSE'])==3 for r in summary['metrics']))
            seeds=json.loads((output/'strict-free-seeds.json').read_text());self.assertTrue(all(not r['selection_uses_target_truth'] for r in seeds))
            failed=root/'failed';failed.mkdir()
            with patch('emfm.evaluation.template_context_validation.study.fit_strict_free',side_effect=RuntimeError('controlled failure')),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'strict free seeds unavailable'):run_template_context_validation(counts,meta,baseline,plan,frozen,failed)
            result=json.loads((failed/'summary.json').read_text())
            self.assertEqual((result['actual_fits'],result['prediction_rows'],result['fit_exceptions']),(36,36,36));self.assertFalse(result['all_strict_free_certificates'])
            self.assertTrue(all(not r['passes_exploratory_gate'] for r in result['exploratory_gates']))
            with self.assertRaises(FileExistsError):run_template_context_validation(counts,meta,baseline,plan,frozen,output)

    def test_axis_truth_parent_covariance_and_nonSlurm_CLI_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);counts,meta,baseline,plan,frozen=self.fixture(root)
            for index,(mutate,message) in enumerate([
                (lambda f:f['references']['a'].update(selected_gene_positions=[999]),'Original gene axis'),
                (lambda f:f['template_cases'][0].update(UMI_source_truth=[.9,.05,.05]),'Nested parent targets'),
                (lambda f:f['template_audits']['a|ctrl'].update(mean_reference=np.zeros_like(f['template_audits']['a|ctrl']['mean_reference'])),'Nested reference')]):
                changed=copy.deepcopy(frozen);mutate(changed);output=root/str(index);output.mkdir()
                with self.assertRaisesRegex(ValueError,message):run_template_context_validation(counts,meta,baseline,plan,changed,output)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/template_context_validation/run.py')]
        for prefix in ['raw','baseline','template']:command+=['--'+prefix+('-input' if prefix=='raw' else '-screen'),'absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
