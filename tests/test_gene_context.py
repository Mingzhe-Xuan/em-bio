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
from scipy.special import softmax
from emfm.models.gene_context import context_bases,GeneContextMixture,fit_gene_context,direct_objective
from emfm.models.shared_program_deconvolution import ProgramFitSettings,ProgramReference,PreparedProgramMixture,fit_program_mixture
from emfm.evaluation.gene_context import run_gene_context

ROOT=Path(__file__).resolve().parents[1]


class GeneContextTests(unittest.TestCase):
    def test_cross_type_covariance_recovers_common_signal_and_removes_independent_type_noise(self):
        base=np.array([[.4,.1],[.2,.4],[.15,.2],[.15,.1],[.1,.2]])
        direction=np.array([1.,-.5,.3,-.2,-.6]);z=np.array([1.,-1.,1.,-1.])
        reference=softmax(np.log(base)[:,:,None]+direction[:,None,None]*z[None,None,:],axis=0)
        bases,audit=context_bases(reference,sign_seed=3)
        expected=np.outer(direction-direction.mean(),direction-direction.mean())*np.var(z,ddof=1)
        np.testing.assert_allclose(bases['cross_type_covariance']@bases['cross_type_covariance'].T,expected,atol=1e-12)
        np.testing.assert_array_equal(np.sum(bases['cross_type_covariance']**2,axis=1),np.sum(bases['cross_type_gene_sign_control']**2,axis=1))
        self.assertFalse(audit['target_observations_used']);self.assertEqual(bases['fixed'].shape,(5,0))
        other=np.array([.1,.2,-.4,-.5,.6]);independent=np.stack([direction[:,None]*z,other[:,None]*np.array([1.,1.,-1.,-1.])],axis=1)
        bases,audit=context_bases(softmax(np.log(base)[:,:,None]+independent,axis=0),sign_seed=3)
        self.assertEqual(bases['cross_type_covariance'].shape[1],0)
        self.assertGreater(bases['mean_log_covariance'].shape[1],0)
        with self.assertRaises(TypeError):context_bases(reference,sign_seed=3,target_counts=np.ones(5))
        with self.assertRaises(ValueError):context_bases(reference[:,:,:1],sign_seed=3)

    def model(self):
        reference=np.array([[.4,.1],[.2,.4],[.15,.2],[.15,.1],[.1,.2]])
        basis=np.array([[1.,.2],[-.5,.7],[.3,-.8],[-.2,.4],[-.6,-.5]])
        return GeneContextMixture([30,40,10,15,5],reference,basis)

    def test_profile_gradient_and_off_simplex_direct_extension(self):
        model=self.model();theta=np.array([.4,.6]);beta=np.array([.2,-.3]);answer=model.evaluate(theta,beta)
        np.testing.assert_allclose(answer['profile'].sum(axis=0),1.,atol=1e-14)
        np.testing.assert_allclose(answer['allocation'].sum(axis=1),model.q,atol=1e-14)
        vector=np.r_[theta*1.03,beta];value,gradient=direct_objective(model,vector)
        h=1e-6
        numerical=np.array([(direct_objective(model,vector+np.eye(4)[i]*h)[0]-direct_objective(model,vector-np.eye(4)[i]*h)[0])/(2*h) for i in range(4)])
        np.testing.assert_allclose(gradient,numerical,atol=4e-10,rtol=1e-6)
        self.assertAlmostEqual(value,answer['objective'],places=13)
        with self.assertRaises(ValueError):direct_objective(model,np.array([-1.,2.,0.,0.]))
        with self.assertRaises(ValueError):model.evaluate([.5,.6],beta)

    def test_concave_Q_gradient_hessian_and_posterior_objective(self):
        model=self.model();theta=np.array([.3,.7]);beta=np.array([.1,-.2]);allocation=model.evaluate(theta,beta)['allocation']
        value,gradient,hessian=model.Q(beta,allocation);h=1e-6;directions=np.eye(2)
        numeric=np.array([(model.Q(beta+v*h,allocation)[0]-model.Q(beta-v*h,allocation)[0])/(2*h) for v in directions])
        numeric_hessian=np.column_stack([-(model.Q(beta+v*h,allocation)[1]-model.Q(beta-v*h,allocation)[1])/(2*h) for v in directions])
        np.testing.assert_allclose(gradient,numeric,atol=3e-10)
        np.testing.assert_allclose(hessian,numeric_hessian,atol=3e-10)
        self.assertGreater(np.linalg.eigvalsh(hessian).min(),0)
        answer=model.evaluate(theta,beta)
        np.testing.assert_allclose(gradient,-answer['gradient_beta'],atol=1e-14)
        self.assertAlmostEqual(answer['objective']-answer['negative_log_score_per_read'],float(beta@beta)/(2*model.total))

    def test_GEM_is_monotone_and_matches_direct_MAP(self):
        model=self.model();settings=ProgramFitSettings(max_iterations=2000)
        em=fit_gene_context(model,solver='em',settings=settings);direct=fit_gene_context(model,solver='direct',settings=settings)
        self.assertTrue(em['converged']);self.assertTrue(direct['converged'])
        self.assertLessEqual(np.max(np.diff(em['objective_history_per_read'])),settings.monotonic_tolerance)
        self.assertTrue(all(x>=0 for x in em['Q_increments']))
        self.assertAlmostEqual(em['penalized_objective_per_read'],direct['penalized_objective_per_read'],places=9)
        np.testing.assert_allclose(em['weights'],direct['weights'],atol=5e-5)
        self.assertFalse(em['global_optimum_certified']);self.assertFalse(em['unconditional_cell_number_identification'])

    def test_interior_synthetic_recovery_and_local_nonidentification_counterexample(self):
        original=self.model();basis=original.basis[:,:1]
        generator=GeneContextMixture(np.ones(5),original.reference,basis)
        truth=np.array([.3,.7]);beta=np.array([.6]);p=generator.evaluate(truth,beta)['probability']
        model=GeneContextMixture(1e7*p,original.reference,basis)
        fit=fit_gene_context(model,solver='direct')
        self.assertTrue(fit['converged']);np.testing.assert_allclose(fit['weights'],truth,atol=1e-5)
        np.testing.assert_allclose(fit['context_coefficients'],beta,atol=1e-5)
        self.assertEqual(fit['data_jacobian_rank'],fit['data_parameter_dimension'])
        ambiguous=GeneContextMixture([50,50],np.array([[.8,.2],[.2,.8]]),np.array([[1.],[-1.]]))
        rank=ambiguous.local_data_rank(np.array([.5,.5]),np.array([0.]))
        self.assertEqual((rank['data_jacobian_rank'],rank['data_parameter_dimension']),(1,2))
        self.assertTrue(rank['prior_excluded_from_data_rank'])

    def test_zero_rank_delegates_unchanged_old_solver(self):
        model=self.model();zero=GeneContextMixture(model.counts,model.reference,np.empty((5,0)))
        from dataclasses import replace
        settings=ProgramFitSettings()
        for solver in ['em','direct']:
            old=fit_program_mixture(PreparedProgramMixture(model.counts,ProgramReference(model.reference,model.reference)),solver=solver,
                settings=replace(settings,response_bounds=(0.,0.)),initial_response=0.)
            fit=fit_gene_context(zero,solver=solver,settings=settings)
            np.testing.assert_array_equal(fit['weights'],old['weights'])
            self.assertEqual(fit['objective_history_per_read'],old['objective_history_per_read'])

    def fixture(self,root):
        import pandas as pd
        from scipy import sparse
        from emfm.evaluation.program_screen import run_screen
        baseline=json.loads((ROOT/'configs/deconvolution-program-screen-labeled-v2.json').read_text())
        baseline.update(expected_donors=3,minimum_source_cells=1,expected_observed_pools=6,expected_fit_calls=60,expected_prediction_rows=72,
            gene_selection={'identity_genes':3,'response_genes':3,'minimum_total':1},missing_type_policy={'mode':'exclude_exact_count','expected_excluded_cells':0})
        baseline['fit_settings']['max_iterations']=100
        plan=json.loads((ROOT/'configs/deconvolution-gene-context-v1.json').read_text())
        plan.update(expected_training_donors=2,expected_pools=6,expected_fit_calls=48,expected_prediction_rows=48,expected_imported_free_fits=12,
            minimum_converged_pools=4,required_improved_donors=2,fit_settings=baseline['fit_settings'])
        values=[];meta=[]
        for donor,bias in [('a',[1,1,1,1,1]),('b',[2,1,1,1,1]),('c',[1,1,2,1,1])]:
            for condition,data in [('ctrl',[[40,2,5,3,1],[2,40,5,3,1],[1,1,2,1,45]]),('stim',[[20,1,25,4,1],[1,20,25,4,1],[1,1,20,1,27]])]:
                for label,row in zip(['CD4 T cells','CD8 T cells','B cells'],data):
                    values.append(np.asarray(row)*bias);meta.append({'ind':donor,'stim':condition,'cell':label})
        counts=sparse.csr_matrix(values);metadata=pd.DataFrame(meta);output=root/'baseline';output.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):run_screen(counts,metadata,baseline,output)
        cohort=json.loads((output/'cohort.json').read_text());cases=json.loads((output/'cases.json').read_text())
        predictions=[json.loads(line) for line in (output/'predictions.jsonl').read_text().splitlines()]
        parent_fits={r['fit_id']:r for r in (json.loads(line) for line in (output/'fit-traces.jsonl').read_text().splitlines())}
        frozen={'cohort':cohort,'cases':cases,'predictions':predictions,'references':{d:json.loads((output/('reference-'+d+'.json')).read_text()) for d in cohort['donors']},
            'sampling_cases':[{**c,'UMI_source_truth':c['UMI_source_proportions']} for c in cases],
            'regression_cases':[{**c,'UMI_source_truth':c['UMI_source_proportions']} for c in cases],
            'free_fits':[{'case_id':r['case_id'],'solver':r['solver'],**{k:parent_fits[r['fit_id']][k] for k in ['weights','seconds']}} for r in predictions if r['method']=='known_condition']}
        return counts,metadata,baseline,plan,frozen

    def test_full_tiny_pipeline_counts_replays_costs_and_all_controlled_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);counts,meta,baseline,plan,frozen=self.fixture(root)
            output=root/'new';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):summary=run_gene_context(counts,meta,baseline,plan,frozen,output)
            self.assertEqual((summary['actual_fits'],summary['prediction_rows'],summary['imported_free_fits']),(48,48,12))
            self.assertTrue(summary['all_fixed_replays_available']);self.assertGreater(summary['imported_free_fit_seconds'],0)
            self.assertEqual(summary['fit_exceptions'],0);self.assertEqual(len(summary['metrics']),8)
            audits=json.loads((output/'reference-context-audit.json').read_text())
            self.assertTrue(all(not a['target_observations_used'] for a in audits))
            rows=[json.loads(line) for line in (output/'predictions.jsonl').read_text().splitlines()]
            self.assertTrue(all(not r['target_pure_type_inputs_used_for_fit'] and not r['oracle'] for r in rows))
            failed=root/'failed';failed.mkdir()
            with patch('emfm.evaluation.gene_context.study.fit_gene_context',side_effect=RuntimeError('controlled failure')),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'Original fixed replay unavailable'):run_gene_context(counts,meta,baseline,plan,frozen,failed)
            summary=json.loads((failed/'summary.json').read_text())
            self.assertEqual((summary['actual_fits'],summary['prediction_rows'],summary['fit_exceptions']),(48,48,48))
            self.assertFalse(summary['all_fixed_replays_available']);self.assertFalse((failed/'completed.json').exists())
            with self.assertRaises(FileExistsError):run_gene_context(counts,meta,baseline,plan,frozen,output)

    def test_changed_axis_or_parent_truth_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);counts,meta,baseline,plan,frozen=self.fixture(root)
            changed=copy.deepcopy(frozen);changed['references']['a']['selected_gene_positions']=[999]
            output=root/'bad-axis';output.mkdir()
            with self.assertRaisesRegex(ValueError,'Original gene axis'):run_gene_context(counts,meta,baseline,plan,changed,output)
            changed=copy.deepcopy(frozen);changed['sampling_cases'][0]['UMI_source_truth']=[.9,.05,.05]
            output=root/'bad-parent';output.mkdir()
            with self.assertRaisesRegex(ValueError,'Imported free source targets'):run_gene_context(counts,meta,baseline,plan,changed,output)

    def test_CLI_requires_Slurm_before_actual_inputs(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/gene_context/run.py')]
        for prefix in ['raw','baseline','sampling','regression','initialization','capacity']:command+=['--'+prefix+('-input' if prefix=='raw' else '-screen'),'absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
