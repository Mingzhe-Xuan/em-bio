import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.special import softmax
from emfm.models.context_deconvolution import ContextMixture,fit_context_mixture
from emfm.models.rna_sampling_context import RNASamplingMixture,fit_rna_sampling_mixture
from emfm.models.shared_program_deconvolution import ProgramFitSettings

ROOT=Path(__file__).resolve().parents[1]


class RNASamplingContextTests(unittest.TestCase):
    def setUp(self):
        self.reference=(.9*np.eye(6)+np.full((6,6),.1/6)).reshape(6,3,2)
        self.yields=np.array([[2.,1.],[1.,4.],[3.,.5]])
        self.theta=np.array([.2,.3,.5]);self.rho=np.array([.7,.3]);self.beta=np.array([np.log(.7/.3)])

    def test_analytic_likelihood_and_concave_Q_derivatives(self):
        model=RNASamplingMixture([40,30,10,5,8,7],self.reference,self.yields);theta=self.theta;beta=self.beta
        answer=model.evaluate(theta,beta);eps=1e-6
        for direction in [np.array([1,-1,0]),np.array([1,0,-1])]:
            numerical=(model.evaluate(theta+eps*direction,beta)['objective']-model.evaluate(theta-eps*direction,beta)['objective'])/(2*eps)
            self.assertAlmostEqual(numerical,float(answer['gradient_theta']@direction),places=8)
        numerical=(model.evaluate(theta,beta+eps)['objective']-model.evaluate(theta,beta-eps)['objective'])/(2*eps)
        self.assertAlmostEqual(numerical,answer['gradient_beta'][0],places=8)
        rho=softmax(np.r_[beta,0.]);step=np.array([1.,-1.])
        left=rho+eps*step;right=rho-eps*step
        numerical=(model.evaluate(theta,np.log(left[:-1]/left[-1]))['objective']-model.evaluate(theta,np.log(right[:-1]/right[-1]))['objective'])/(2*eps)
        self.assertAlmostEqual(numerical,float(answer['gradient_context']@step),places=8)
        allocation=answer['allocation'];self.assertAlmostEqual(allocation.sum(),1.)
        value,gradient,negative_hessian=model.Q(beta,allocation)
        numerical=(model.Q(beta+eps,allocation)[0]-model.Q(beta-eps,allocation)[0])/(2*eps)
        curvature=(model.Q(beta+eps,allocation)[1]-model.Q(beta-eps,allocation)[1])/(2*eps)
        self.assertAlmostEqual(numerical,gradient[0],places=8)
        np.testing.assert_allclose(curvature,-negative_hessian[:,0],atol=1e-9,rtol=0)
        self.assertTrue(np.linalg.eigvalsh(negative_hessian).min()>0)

    def test_identifiable_conditional_calibration_and_GEM_monotonicity(self):
        psi=self.yields*self.rho[None,:]/(self.yields@self.rho)[:,None]
        counts=np.einsum('gkd,k,kd->g',self.reference,self.theta,psi)*600000
        model=RNASamplingMixture(counts,self.reference,self.yields)
        expected_cells=self.theta/(self.yields@self.rho);expected_cells/=expected_cells.sum()
        results=[]
        for solver in ['em','direct']:
            fit=fit_rna_sampling_mixture(model,solver=solver)
            self.assertTrue(fit['converged'])
            np.testing.assert_allclose(fit['weights'],self.theta,atol=2e-6,rtol=0)
            np.testing.assert_allclose(fit['context_coordinates'],self.rho,atol=3e-6,rtol=0)
            np.testing.assert_allclose(fit['conditional_calibrated_cell_fractions'],expected_cells,atol=3e-6,rtol=0)
            self.assertLessEqual(max(np.diff(fit['objective_history_per_read'])),1e-10)
            if solver=='em':
                self.assertIn('generalized_EM',fit['algorithm']);self.assertTrue(all(value>=0 for value in fit['Q_increments']))
            self.assertFalse(fit['unconditional_cell_number_identification']);results.append(fit)
        self.assertAlmostEqual(results[0]['negative_log_score_per_read'],results[1]['negative_log_score_per_read'],places=9)

    def test_common_template_scale_invariance_and_type_scale_nonidentification(self):
        model=RNASamplingMixture([40,30,10,5,8,7],self.reference,self.yields);before=model.evaluate(self.theta,self.beta)
        scale=np.array([10.,.1]);new_rho=self.rho/scale;new_rho/=new_rho.sum()
        changed=RNASamplingMixture(model.counts,self.reference,self.yields*scale[None,:])
        after=changed.evaluate(self.theta,np.array([np.log(new_rho[0]/new_rho[1])]))
        for name in ['objective','RNA_context_weights','conditional_calibrated_cell_fractions']:
            np.testing.assert_allclose(before[name],after[name],atol=1e-14,rtol=0)
        biased=RNASamplingMixture(model.counts,self.reference,self.yields*np.array([1.,3.,.1])[:,None]).evaluate(self.theta,self.beta)
        self.assertAlmostEqual(before['objective'],biased['objective'],places=13)
        self.assertGreater(np.linalg.norm(before['conditional_calibrated_cell_fractions']-biased['conditional_calibrated_cell_fractions']),.1)

    def test_constant_yields_recover_normalized_sharing_and_wrong_yields_can_harm(self):
        constant=np.broadcast_to(np.array([1.,2.,3.])[:,None],(3,2))
        new=RNASamplingMixture([40,30,10,5,8,7],self.reference,constant)
        old=ContextMixture(new.counts,self.reference,[0,0,0])
        self.assertAlmostEqual(new.evaluate(self.theta,self.beta)['objective'],old.evaluate(self.theta,self.rho[None,:])['objective'],places=13)
        a=fit_rna_sampling_mixture(new,solver='direct');b=fit_context_mixture(old,solver='direct')
        self.assertAlmostEqual(a['negative_log_score_per_read'],b['negative_log_score_per_read'],places=9)
        psi=self.yields*self.rho[None,:]/(self.yields@self.rho)[:,None]
        counts=np.einsum('gkd,k,kd->g',self.reference,self.theta,psi)*600000
        correct=fit_rna_sampling_mixture(RNASamplingMixture(counts,self.reference,self.yields),solver='direct')
        wrong=fit_rna_sampling_mixture(RNASamplingMixture(counts,self.reference,constant),solver='direct')
        self.assertGreater(wrong['negative_log_score_per_read']-correct['negative_log_score_per_read'],.001)

    def test_rank_one_yields_only_reparameterize_old_sharing_and_small_logit_is_not_stationarity(self):
        type_scale=np.array([2.,1.,3.]);donor_scale=np.array([4.,.5])
        rank_one=type_scale[:,None]*donor_scale[None,:]
        model=RNASamplingMixture([40,30,10,5,8,7],self.reference,rank_one)
        induced=self.rho*donor_scale;induced/=induced.sum()
        old=ContextMixture(model.counts,self.reference,[0,0,0])
        answer=model.evaluate(self.theta,self.beta)
        self.assertAlmostEqual(answer['objective'],old.evaluate(self.theta,induced[None,:])['objective'],places=13)
        expected=self.theta/type_scale;expected/=expected.sum()
        np.testing.assert_allclose(answer['conditional_calibrated_cell_fractions'],expected,atol=1e-14,rtol=0)
        psi=self.yields*self.rho[None,:]/(self.yields@self.rho)[:,None]
        counts=np.einsum('gkd,k,kd->g',self.reference,self.theta,psi)*100000
        boundary=RNASamplingMixture(counts,self.reference,self.yields).evaluate(self.theta,[-100.])
        self.assertLess(np.max(np.abs(boundary['gradient_beta'])),1e-30)
        from emfm.models.rna_sampling_context.fit import _stationarity
        self.assertGreater(_stationarity(boundary,self.theta),.1)

    def test_invalid_inputs_and_failed_gate(self):
        with self.assertRaises(ValueError):RNASamplingMixture([1,2],[1,2],[[1]])
        with self.assertRaises(ValueError):RNASamplingMixture([1]*6,self.reference,np.zeros((3,2)))
        model=RNASamplingMixture([100,20,30,40,20,10],self.reference,self.yields)
        with self.assertRaises(ValueError):model.evaluate(self.theta,[np.nan])
        with self.assertRaises(ValueError):model.Q(self.beta,np.zeros((3,2)))
        result=fit_rna_sampling_mixture(model,solver='em',settings=ProgramFitSettings(max_iterations=1))
        self.assertFalse(result['converged']);self.assertEqual(result['status'],'failed_convergence_gate')

    def test_optional_trial_adapter_gradient_and_legacy_initialization(self):
        from emfm.models.rna_sampling_context.fit import _direct_objective
        model=RNASamplingMixture([40,30,10,5,8,7],self.reference,self.yields)
        vector=np.r_[np.array([.2,.3,.55]),self.beta];eps=1e-6
        with self.assertRaises(ValueError):_direct_objective(model,vector,False)
        value,gradient=_direct_objective(model,vector,True)
        numeric=[]
        for direction in np.eye(len(vector)):
            numeric.append((_direct_objective(model,vector+eps*direction,True)[0]-_direct_objective(model,vector-eps*direction,True)[0])/(2*eps))
        np.testing.assert_allclose(gradient,numeric,atol=2e-9,rtol=0)
        for solver in ['em','direct']:
            a=fit_rna_sampling_mixture(model,solver=solver)
            b=fit_rna_sampling_mixture(model,solver=solver,initial_weights=np.full(3,1/3),initial_context=np.full(2,.5),direct_simplex_adapter=False)
            for name in ['weights','context_coordinates','objective_history_per_read']:np.testing.assert_array_equal(a[name],b[name])
        with self.assertRaises(ValueError):fit_rna_sampling_mixture(model,solver='em',initial_weights=[0,.5,.5])
        with self.assertRaises(ValueError):fit_rna_sampling_mixture(model,solver='em',initial_context=[.5,.6])
        with self.assertRaises(ValueError):_direct_objective(model,np.r_[[-1.,1.,1.],self.beta],True)
        result=fit_rna_sampling_mixture(model,solver='direct',initial_weights=[.2,.3,.5],initial_context=[.7,.3],direct_simplex_adapter=True)
        self.assertAlmostEqual(result['weights'].sum(),1.);self.assertTrue(np.all(result['weights']>=0))

    def test_tiny_bulk_screen_replays_parents_and_preserves_all_failed_attempts(self):
        import pandas as pd
        from scipy import sparse
        from emfm.evaluation.program_screen import run_screen
        from emfm.evaluation.context_deconvolution import run_context_deconvolution
        from emfm.evaluation.rna_sampling_context import run_rna_sampling_screen
        baseline=json.loads((ROOT/'configs/deconvolution-program-screen-labeled-v2.json').read_text())
        baseline.update(expected_donors=3,minimum_source_cells=1,expected_observed_pools=6,expected_fit_calls=60,expected_prediction_rows=72,
            gene_selection={'identity_genes':3,'response_genes':3,'minimum_total':1},missing_type_policy={'mode':'exclude_exact_count','expected_excluded_cells':0})
        baseline['fit_settings']['max_iterations']=100
        coupled=json.loads((ROOT/'configs/deconvolution-coupled-context-v1.json').read_text())
        coupled.update(expected_training_donors=2,expected_pools=6,expected_fit_calls=60,expected_prediction_rows=60,fit_settings=baseline['fit_settings'])
        plan=json.loads((ROOT/'configs/deconvolution-rna-sampling-context-v1.json').read_text())
        plan.update(expected_training_donors=2,expected_pools=6,expected_fit_calls=72,expected_prediction_rows=72,fit_settings=baseline['fit_settings'])
        values=[];meta=[]
        for donor in ['a','b','c']:
            for condition,data in [('ctrl',[[40,2,5,3,0],[2,40,5,3,0],[1,1,2,1,45]]),('stim',[[20,1,25,4,0],[1,20,25,4,0],[1,1,20,1,27]])]:
                for label,row in zip(['CD4 T cells','CD8 T cells','B cells'],data):values.append(row);meta.append({'ind':donor,'stim':condition,'cell':label})
        counts=sparse.csr_matrix(values);metadata=pd.DataFrame(meta)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);old=root/'old';old.mkdir();middle=root/'middle';middle.mkdir();output=root/'new';output.mkdir()
            run_screen(counts,metadata,baseline,old);cohort=json.loads((old/'cohort.json').read_text())
            frozen={'cohort':cohort,'cases':json.loads((old/'cases.json').read_text()),
                'predictions':[json.loads(line) for line in (old/'predictions.jsonl').read_text().splitlines()],
                'references':{d:json.loads((old/('reference-'+d+'.json')).read_text()) for d in cohort['donors']}}
            run_context_deconvolution(counts,metadata,baseline,coupled,frozen,middle)
            frozen['coupled_predictions']=[json.loads(line) for line in (middle/'predictions.jsonl').read_text().splitlines()]
            result=run_rna_sampling_screen(counts,metadata,baseline,plan,frozen,output)
            self.assertEqual((result['observed_pools'],result['actual_fits'],result['prediction_rows']),(6,72,72))
            rows=[json.loads(line) for line in (output/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(len({r['fit_id'] for r in rows}),72)
            self.assertTrue(all(r['prediction'] is not None and not r['target_yields_used'] for r in rows))
            for audit in json.loads((output/'yields-audit.json').read_text()):
                self.assertNotIn(audit['case_id'].split('|')[0],audit['training_donors'])
                self.assertFalse(audit['target_yields_used'])
                self.assertEqual(np.asarray(audit['used_relative_yields']).shape,(3,2))
            for row in rows:
                if row['method'] in ('uniform','normalized_shared_old','independent_flat'):self.assertIsNone(row['conditional_cell_prediction'])
            failed_output=root/'failure';failed_output.mkdir()
            with patch('emfm.evaluation.rna_sampling_context.study.fit_rna_sampling_mixture',side_effect=RuntimeError('controlled fixture failure')):
                failed=run_rna_sampling_screen(counts,metadata,baseline,plan,frozen,failed_output)
            failed_rows=[json.loads(line) for line in (failed_output/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual((failed['actual_fits'],len(failed_rows)),(72,72))
            expected={r['fit_id'] for r in rows if r['method'] in ('constant_yield','context_yield','context_shift_1')}
            self.assertEqual({r['fit_id'] for r in failed_rows if r['prediction'] is None},expected)
            self.assertEqual(len(expected),36)
            with self.assertRaises(FileExistsError):run_rna_sampling_screen(counts,metadata,baseline,plan,frozen,output)
            repaired=dict(plan,solvers=['direct'],expected_fit_calls=36,expected_prediction_rows=36,
                          direct_simplex_adapter=True,write_exception_report=True)
            repaired_output=root/'direct-adapter';repaired_output.mkdir()
            result=run_rna_sampling_screen(counts,metadata,baseline,repaired,frozen,repaired_output)
            self.assertEqual(result['actual_fits'],36)
            self.assertEqual(json.loads((repaired_output/'fit-exceptions.json').read_text()),[])
            traces=[json.loads(line) for line in (repaired_output/'fit-traces.jsonl').read_text().splitlines()]
            self.assertTrue(all(r['direct_simplex_adapter'] for r in traces if r['method'] in ('constant_yield','context_yield','context_shift_1')))

    def test_CLI_rejects_actual_nonSlurm_execution(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/rna_sampling_context/run.py')]
        for option in ['raw-input','raw-status','baseline-screen','baseline-status','eligibility-input','eligibility-status','coupled-screen','coupled-status','storage-root','run-id','expected-source']:command+=['--'+option,'absent']
        result=subprocess.run(command,capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
