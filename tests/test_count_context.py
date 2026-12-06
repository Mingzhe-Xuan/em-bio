import contextlib
import copy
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
from scipy.special import softmax
from emfm.models.count_context import CountContextSettings,fit_count_context,count_context_bases
from emfm.models.gene_context import context_bases
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.evaluation.count_context import run_count_context
from emfm.evaluation.count_context.inputs import prepare_count_cases
import test_type_response_capacity as capacity_tests

ROOT=Path(__file__).resolve().parents[1]


class CountContextTests(unittest.TestCase):
    def exact_model(self):
        rng=np.random.default_rng(6);a=rng.normal(0,.2,(7,3));b=rng.normal(0,.3,(7,4));c=rng.normal(3,.2,(3,4))
        expected=np.exp(a[:,:,None]+b[:,None,:]+c[None,:,:])
        common=b-b.mean(axis=1,keepdims=True);common-=common.mean(axis=0,keepdims=True)
        return expected-.5,expected,common

    def test_exact_pairwise_model_recovery_monotone_IPF_margins_and_gauge(self):
        raw,expected,common=self.exact_model();fit=fit_count_context(raw,pseudocount=.5)
        self.assertTrue(fit['converged']);self.assertLessEqual(max(fit['relative_pairwise_margin_errors']),1e-8)
        np.testing.assert_allclose(fit['expected_counts'],expected,rtol=2e-7)
        np.testing.assert_allclose(fit['common_log_gene_effect'],common,atol=2e-7)
        self.assertTrue(np.all(np.diff(fit['objective_history_per_read'])<=1e-10))
        self.assertGreaterEqual(fit['minimum_analytic_substep_improvement_per_read'],-1e-10)
        self.assertLess(fit['log_factor_reconstruction_max_relative_error'],1e-8)
        np.testing.assert_allclose(fit['common_log_gene_effect'].mean(axis=0),0.,atol=1e-13)
        np.testing.assert_allclose(fit['common_log_gene_effect'].mean(axis=1),0.,atol=1e-13)
        np.testing.assert_allclose(fit['type_donor_probabilities'].sum(axis=0),1.,atol=1e-14)
        self.assertFalse(fit['cell_number_calibration']);self.assertTrue(fit['existing_IPF_framework_not_original_algorithm'])

    def test_conditional_multinomial_score_and_count_scale_invariance(self):
        raw,_,_=self.exact_model();fit=fit_count_context(raw,pseudocount=.5);n=raw+.5;total=n.sum()
        p=fit['type_donor_probabilities'];analytic=(p*n.sum(axis=0,keepdims=True)-n).sum(axis=1)/total
        loga,logb=fit['log_gene_type_factor'],fit['log_gene_donor_factor'];h=1e-5
        def loss(beta):
            profile=softmax(loga[:,:,None]+beta[:,None,:],axis=0)
            return -np.sum(n*np.log(profile))/total
        for g,d in [(0,0),(2,1),(6,3)]:
            delta=np.zeros_like(logb);delta[g,d]=h
            self.assertAlmostEqual((loss(logb+delta)-loss(logb-delta))/(2*h),analytic[g,d],places=8)
        self.assertAlmostEqual(loss(logb),fit['conditional_negative_log_score_per_read'],places=12)
        scaled=fit_count_context(raw*11,pseudocount=5.5)
        np.testing.assert_allclose(scaled['common_log_gene_effect'],fit['common_log_gene_effect'],atol=1e-12)
        np.testing.assert_allclose(scaled['type_donor_probabilities'],p,atol=1e-13)

    def test_low_count_nonexpressing_type_does_not_have_equal_fold_change_influence(self):
        mean=np.array([[.45,.00001],[.25,.6],[.2,.3],[.1,.09999]])
        truth=np.array([.5,-.3,.1,-.3])[:,None]*np.array([-.8,0.,.8])[None,:]
        profile=softmax(np.log(mean)[:,:,None]+truth[:,None,:],axis=0)
        counts=np.zeros_like(profile);counts[:,0]=np.round(1e6*profile[:,0]);rng=np.random.default_rng(9)
        for d in range(3):counts[:,1,d]=rng.multinomial(20,profile[:,1,d])
        self.assertTrue(np.all(counts[0,1]==0))
        reference=(counts+.5)/(counts+.5).sum(axis=0,keepdims=True)
        log=np.log(reference);log-=log.mean(axis=2,keepdims=True);log-=log.mean(axis=0,keepdims=True);old=log.mean(axis=1)
        fit=fit_count_context(counts,pseudocount=.5);self.assertTrue(fit['converged'])
        self.assertLess(np.linalg.norm(fit['common_log_gene_effect']-truth),.5*np.linalg.norm(old-truth))

    def test_source_budget_failures_invalid_inputs_and_matched_covariance_controls(self):
        raw,_,_=self.exact_model();fit=fit_count_context(raw,pseudocount=.5)
        reference=(raw+.5)/(raw+.5).sum(axis=0,keepdims=True);bases,_=context_bases(reference,sign_seed=2)
        choices,audit=count_context_bases(fit,bases['mean_log_covariance'],sign_seed=3)
        np.testing.assert_array_equal(np.sum(choices['count']**2,axis=1),np.sum(choices['own_sign']**2,axis=1))
        np.testing.assert_allclose(choices['count'].T@choices['count'],choices['log_directions_count_spectrum'].T@choices['log_directions_count_spectrum'],atol=1e-12)
        self.assertLessEqual(audit['rank'],bases['mean_log_covariance'].shape[1])
        failed=fit_count_context(raw,pseudocount=.5,settings=CountContextSettings(max_iterations=1))
        self.assertFalse(failed['converged'])
        with self.assertRaisesRegex(ValueError,'Certified source'):count_context_bases(failed,bases['mean_log_covariance'],sign_seed=3)
        for bad in [np.zeros_like(raw),-np.ones_like(raw),raw[:,:,:1]]:
            with self.assertRaises(ValueError):fit_count_context(bad,pseudocount=.5)
        with self.assertRaises(ValueError):fit_count_context(raw,pseudocount=0)
        with self.assertRaises(ValueError):fit_count_context(raw,pseudocount=.5,settings=CountContextSettings(max_iterations=0))

    def cases(self):
        plan=json.loads((ROOT/'configs/deconvolution-count-context-v1.json').read_text())
        plan.update(expected_pools=4,expected_fit_calls=40,expected_prediction_rows=40,expected_source_fits=8)
        plan['datasets']={name:{'expected_pools':2,'expected_donors':2,'minimum_converged_pools':2,'required_improved_donors':1} for name in ['kang','baron']}
        plan['fit_settings']['max_iterations']=200
        raw,_,_=self.exact_model();training=np.round(raw);reference=(training+.5)/(training+.5).sum(axis=0,keepdims=True);cases=[]
        for dataset in plan['datasets']:
            for i in range(2):
                joint=np.full(12,1/12);p=reference.reshape(7,12)@joint;observed=np.round(10000*p)
                parent=fit_strict_free(TemplateGeneContext(observed,reference,np.empty((7,0))))
                cases.append({'dataset':dataset,'case_id':dataset+str(i)+'|state','donor':dataset+str(i),'condition':'state','types':['a','b','c'],'genes':np.arange(7),
                    'reference':reference,'observed':observed,'truth':np.array([1/3]*3),'parent_free_fit':parent,'training_counts':np.transpose(training,(2,0,1)),
                    'training_audit':{'training_donors':['t0','t1','t2','t3']},'training_counts_replay_original_reference':True})
        return cases,plan

    def test_complete40_targets8_sources_paid_seed_replay_and_all_controlled_failures(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/'new';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):summary=run_count_context(cases,plan,output)
            self.assertEqual((summary['actual_fits'],summary['prediction_rows'],summary['source_IPF_calls'],summary['source_IPF_converged']),(40,40,8,8))
            self.assertEqual(summary['new_paid_free_seeds'],4);self.assertTrue(summary['all_parent_free_replays']);self.assertEqual(summary['fit_exceptions'],0)
            self.assertGreater(summary['source_attempt_seconds_included_in_preparation'],0);self.assertEqual(len(summary['development_gates']),4)
            with gzip.open(output/'fit-traces.jsonl.gz','rt',encoding='utf-8') as stream:traces=[json.loads(line) for line in stream]
            self.assertEqual(len(traces),40);self.assertTrue((output/'source-bases-and-histories.npz').exists())
            source_failed=root/'source-failed';source_failed.mkdir()
            with patch('emfm.evaluation.count_context.study.fit_count_context',side_effect=RuntimeError('controlled source failure')),contextlib.redirect_stdout(io.StringIO()):
                result=run_count_context(cases,plan,source_failed)
            self.assertEqual((result['actual_fits'],result['source_fit_exceptions'],result['fit_exceptions']),(40,8,32));self.assertFalse(result['all_development_gates_pass'])
            seed_failed=root/'seed-failed';seed_failed.mkdir()
            with patch('emfm.evaluation.count_context.study.fit_strict_free',side_effect=RuntimeError('controlled free failure')),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'strict seeds unavailable'):run_count_context(cases,plan,seed_failed)
            result=json.loads((seed_failed/'summary.json').read_text());self.assertEqual((result['actual_fits'],result['fit_exceptions']),(40,40));self.assertFalse(result['all_development_gates_pass'])
            with self.assertRaises(FileExistsError):run_count_context(cases,plan,output)

    def test_original_input_count_aggregation_excludes_target_and_replays_raw_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            args=capacity_tests.TypeResponseCapacityTests().original_inputs(Path(temporary));cases=prepare_count_cases(*args)
            self.assertEqual(len(cases),10)
            for case in cases:
                self.assertNotIn(case['donor'],case['training_audit']['training_donors']);self.assertTrue(case['training_counts_replay_original_reference'])
                raw=np.transpose(case['training_counts'],(1,2,0));np.testing.assert_allclose((raw+.5)/(raw+.5).sum(axis=0,keepdims=True),case['reference'],atol=1e-14)
            changed=list(args);changed[4]=copy.deepcopy(args[4]);changed[4]['a|ctrl']['case']['UMI_source_truth']=[.9,.05,.05]
            with self.assertRaisesRegex(ValueError,'Original observed'):prepare_count_cases(*changed)

    def test_unique_cases_nonSlurm_and_source_mismatch_guards(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError,'unique original cases'):run_count_context(cases[:-1]+[cases[0]],plan,temporary)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/count_context/run.py')]
        for prefix in ['raw','baseline','kang','baron','pancreas','decomposition','capacity']:command+=['--'+prefix+'-input','absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',env=env);self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)
        env.update(SLURM_JOB_ID='fixture',EMFM_JOB_SOURCE_COMMIT='b'*40)
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',env=env);self.assertEqual(result.returncode,1);self.assertIn('Exact submitted source',result.stderr)


if __name__=='__main__':unittest.main()
