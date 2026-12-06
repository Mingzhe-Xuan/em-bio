import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy import sparse
from emfm.models.context_deconvolution import ContextMixture,relative_alignment,fit_context_mixture,fit_flat_reference
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.evaluation.context_deconvolution import run_context_deconvolution
from emfm.evaluation.program_screen import run_screen

ROOT=Path(__file__).resolve().parents[1]


class ContextDeconvolutionTests(unittest.TestCase):
    def reference(self):
        return (.9*np.eye(6)+np.full((6,6),.1/6)).reshape(6,3,2)

    def test_gradients_and_expected_allocation_agree_with_read_enumeration(self):
        reference=self.reference();theta=np.array([.2,.3,.5]);context=np.array([[.7,.3],[.4,.6]])
        prepared=ContextMixture([40,30,10,5,8,7],reference,[0,0,1]);answer=prepared.evaluate(theta,context)
        eps=1e-6
        for k in range(2):
            direction=np.eye(3)[k]-np.eye(3)[-1]
            difference=(prepared.evaluate(theta+eps*direction,context)['objective']-prepared.evaluate(theta-eps*direction,context)['objective'])/(2*eps)
            self.assertAlmostEqual(difference,float(answer['gradient_theta']@direction),places=8)
        for group in range(2):
            direction=np.zeros_like(context);direction[group]=[1,-1]
            difference=(prepared.evaluate(theta,context+eps*direction)['objective']-prepared.evaluate(theta,context-eps*direction)['objective'])/(2*eps)
            self.assertAlmostEqual(difference,float(np.sum(answer['gradient_context']*direction)),places=8)
        enumerated=np.zeros((3,2))
        for gene,relative in enumerate(prepared.relative):
            choices=[(k,d,theta[k]*context[prepared.groups[k],d]*reference[gene,k,d]) for k in range(3) for d in range(2)]
            for k,d,mass in choices:enumerated[k,d]+=relative*mass/sum(item[2] for item in choices)
        np.testing.assert_allclose(prepared.allocation(theta,context),enumerated,atol=1e-15,rtol=0)
        self.assertAlmostEqual(enumerated.sum(),1.)

    def test_identifiable_recovery_monotone_EM_direct_and_convex_bound(self):
        reference=self.reference();theta=np.array([.2,.3,.5]);context=np.array([[.7,.3]])
        profile=np.einsum('gkd,kd->g',reference,theta[:,None]*context)
        prepared=ContextMixture(profile*600000,reference,[0,0,0]);answers=[]
        for solver in ['em','direct']:
            fit=fit_context_mixture(prepared,solver=solver)
            self.assertTrue(fit['converged']);self.assertFalse(fit['global_optimum_certified'])
            np.testing.assert_allclose(fit['weights'],theta,atol=2e-6,rtol=0)
            np.testing.assert_allclose(fit['context_weights'],context,atol=2e-6,rtol=0)
            self.assertLessEqual(max(np.diff(fit['objective_history_per_read'])),1e-10)
            answers.append(fit)
        free=fit_flat_reference(prepared,solver='direct',settings=ProgramFitSettings(objective_tolerance=1e-14,score_tolerance=1e-7))
        self.assertTrue(free['converged'])
        optimum=-float(profile@np.log(profile))
        for fit in answers:
            bound=free['free_family_objective_lower_bound_per_read']
            self.assertLessEqual(bound,fit['negative_log_score_per_read']+1e-12)
            self.assertLessEqual(bound,optimum+1e-12)
            self.assertGreaterEqual(fit['negative_log_score_per_read'],optimum-1e-12)
            self.assertLess(fit['negative_log_score_per_read']-bound,2e-6)
        np.testing.assert_allclose(free['weights'],theta,atol=2e-6,rtol=0)

    def test_wrong_common_context_can_harm_and_free_family_represents_it(self):
        rng=np.random.default_rng(19);reference=rng.uniform(.01,1,(9,2,2));reference/=reference.sum(axis=0,keepdims=True)
        joint=np.array([[.6,.1],[.03,.27]]);target=joint.sum(axis=1)
        counts=np.einsum('gkd,kd->g',reference,joint)*1000000
        prepared=ContextMixture(counts,reference,[0,0])
        shared=fit_context_mixture(prepared,solver='direct');free=fit_flat_reference(prepared,solver='direct')
        self.assertGreater(shared['negative_log_score_per_read']-free['negative_log_score_per_read'],1e-5)
        self.assertGreater(np.linalg.norm(shared['weights']-target),np.linalg.norm(free['weights']-target)+1e-3)
        per_type=fit_context_mixture(ContextMixture(counts,reference,[0,1]),solver='direct')
        self.assertAlmostEqual(per_type['negative_log_score_per_read'],free['negative_log_score_per_read'],places=9)
        np.testing.assert_allclose(per_type['weights'],target,atol=2e-4,rtol=0)

    def test_pairing_controls_preserve_marginals_and_common_relabeling_is_invariant(self):
        reference=self.reference();shifted=relative_alignment(reference,1)
        np.testing.assert_allclose(shifted.mean(axis=2),reference.mean(axis=2),atol=0,rtol=0)
        for k in range(3):
            np.testing.assert_array_equal(np.sort(shifted[:,k],axis=1),np.sort(reference[:,k],axis=1))
        theta=np.array([.2,.3,.5]);context=np.array([[.7,.3]])
        counts=np.einsum('gkd,kd->g',reference,theta[:,None]*context)*10000
        a=fit_context_mixture(ContextMixture(counts,reference,[0,0,0]),solver='direct')
        b=fit_context_mixture(ContextMixture(counts,np.roll(reference,1,axis=2),[0,0,0]),solver='direct')
        self.assertAlmostEqual(a['negative_log_score_per_read'],b['negative_log_score_per_read'],places=10)
        np.testing.assert_allclose(a['weights'],b['weights'],atol=1e-6,rtol=0)
        np.testing.assert_allclose(a['context_weights'],np.roll(b['context_weights'],1,axis=1),atol=1e-6,rtol=0)

    def test_failed_gate_and_invalid_input_are_explicit(self):
        prepared=ContextMixture([100,20,30,40,20,10],self.reference(),[0,0,0])
        fit=fit_context_mixture(prepared,solver='em',settings=ProgramFitSettings(max_iterations=1))
        self.assertFalse(fit['converged']);self.assertEqual(fit['status'],'failed_convergence_gate')
        for reference,groups,counts in [(self.reference()*2,[0,0,0],[1]*6),(self.reference(),[0,2,2],[1]*6),
                                       (self.reference(),[0,0,0],[0]*6),(self.reference(),[0,0,0],[1,2,np.inf,0,0,0])]:
            with self.assertRaises(ValueError):ContextMixture(counts,reference,groups)
        with self.assertRaises(ValueError):prepared.evaluate([.2,.3,.6],[[.5,.5]])

    def test_tiny_bulk_only_complete_screen_replay_and_axis_rejection(self):
        baseline=json.loads((ROOT/'configs/deconvolution-program-screen-labeled-v2.json').read_text())
        baseline.update(expected_donors=3,minimum_source_cells=1,expected_observed_pools=6,expected_fit_calls=60,expected_prediction_rows=72,
            gene_selection={'identity_genes':3,'response_genes':3,'minimum_total':1},missing_type_policy={'mode':'exclude_exact_count','expected_excluded_cells':0})
        baseline['fit_settings']['max_iterations']=100
        plan=json.loads((ROOT/'configs/deconvolution-coupled-context-v1.json').read_text())
        plan.update(expected_training_donors=2,expected_pools=6,expected_fit_calls=60,expected_prediction_rows=60,fit_settings=baseline['fit_settings'])
        values=[];meta=[]
        for donor in ['a','b','c']:
            for condition,data in [('ctrl',[[40,2,5,3,0],[2,40,5,3,0],[1,1,2,1,45]]),('stim',[[20,1,25,4,0],[1,20,25,4,0],[1,1,20,1,27]])]:
                for label,row in zip(['CD4 T cells','CD8 T cells','B cells'],data):values.append(row);meta.append({'ind':donor,'stim':condition,'cell':label})
        counts=sparse.csr_matrix(values);metadata=pd.DataFrame(meta)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);old=root/'old';old.mkdir();output=root/'new';output.mkdir()
            run_screen(counts,metadata,baseline,old);cohort=json.loads((old/'cohort.json').read_text())
            frozen={'cohort':cohort,'cases':json.loads((old/'cases.json').read_text()),
                'predictions':[json.loads(line) for line in (old/'predictions.jsonl').read_text().splitlines()],
                'references':{d:json.loads((old/('reference-'+d+'.json')).read_text()) for d in cohort['donors']}}
            result=run_context_deconvolution(counts,metadata,baseline,plan,frozen,output)
            self.assertEqual((result['observed_pools'],result['actual_fits'],result['prediction_rows']),(6,60,60))
            rows=[json.loads(line) for line in (output/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(len({r['fit_id'] for r in rows}),60)
            for row in rows:
                self.assertFalse(row['target_pure_type_inputs_used_for_fit']);self.assertFalse(row['oracle'])
                self.assertIsNotNone(row['prediction'])
            for method in result['metrics']:
                self.assertEqual(method['feasible_predictions'],6)
                self.assertEqual(len(method['donors']),3)
            with self.assertRaises(FileExistsError):run_context_deconvolution(counts,metadata,baseline,plan,frozen,output)
            failed_output=root/'controlled-failure';failed_output.mkdir()
            with patch('emfm.evaluation.context_deconvolution.study.fit_context_mixture',side_effect=RuntimeError('controlled fixture failure')):
                failed=run_context_deconvolution(counts,metadata,baseline,plan,frozen,failed_output)
            failed_rows=[json.loads(line) for line in (failed_output/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual((failed['actual_fits'],len(failed_rows)),(60,60))
            expected_failure_ids={r['fit_id'] for r in rows if r['method'] not in ('uniform','independent_flat')}
            self.assertEqual({r['fit_id'] for r in failed_rows if r['prediction'] is None},expected_failure_ids)
            self.assertTrue(all(not r['converged'] and r['status']=='fit_exception' for r in failed_rows if r['fit_id'] in expected_failure_ids))
            invalid=copy.deepcopy(frozen);invalid['references']['a']['selected_gene_positions']=[100]
            with self.assertRaisesRegex(ValueError,'Original genes'):run_context_deconvolution(counts,metadata,baseline,plan,invalid,root/'absent')

    def test_CLI_refuses_actual_nonSlurm_execution(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/context_deconvolution/run.py')]
        for option in ['raw-input','raw-status','baseline-screen','baseline-status','eligibility-input','eligibility-status','storage-root','run-id','expected-source']:command+=['--'+option,'absent']
        result=subprocess.run(command,capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
