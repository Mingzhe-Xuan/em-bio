import inspect
import unittest
from unittest.mock import patch
import contextlib
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from scipy.special import softmax
from emfm.models.localized_program_cv import candidate_catalogue,balanced_folds,fit_training_models,heldout_score,transfer_parameters,select_model
from emfm.evaluation.localized_program_cv import run_localized_program_cv
from emfm.evaluation.program_profile import run_program_profile
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free


def tiny():
    rng=np.random.default_rng(91);r=rng.uniform(.1,1.,(16,2,1));r/=r.sum(axis=0,keepdims=True)
    groups=np.repeat(np.arange(4),4);u=np.array([.25,.75]);amplitudes=np.array([5.,1.,1.,1.])
    expected=amplitudes[groups]*(r.reshape(16,2)@u);counts=np.rint(2e7*expected)
    return counts,r,groups,u,amplitudes


class LocalizedProgramCVTests(unittest.TestCase):
    def test_catalogue_support_is_source_only_and_singleton_preserved(self):
        groups=np.r_[np.zeros(4,dtype=int),1,np.full(7,2)]
        c=candidate_catalogue(groups);self.assertEqual([r['eligible'] for r in c],[True,True,False,True])
        self.assertEqual(c[2]['response_genes'],1);self.assertIsNone(c[2]['partition'])
        np.testing.assert_array_equal(c[1]['partition'],groups==0)
        for bad in [groups+.1,np.array([0,3]),np.array([])]:
            with self.assertRaises(ValueError):candidate_catalogue(bad)
        with self.assertRaises(TypeError):candidate_catalogue(groups,query_counts=np.ones(12))

    def test_joint_source_random_folds_balanced_disjoint_complete_and_deterministic(self):
        source=np.r_[np.zeros(4,dtype=int),1,np.full(7,2),np.full(5,3)]
        random=np.random.default_rng(2).permutation(source)
        for seed in range(8):
            assignment,audit=balanced_folds(source,random,seed=seed);repeat,_=balanced_folds(source,random,seed=seed)
            np.testing.assert_array_equal(assignment,repeat)
            for groups in [source,random]:
                for j in np.unique(groups):self.assertLessEqual(abs(np.sum(assignment[groups==j]==0)-np.sum(assignment[groups==j]==1)),1)
            self.assertEqual(len(assignment),len(source));self.assertFalse(audit['query_counts_used'])
            self.assertTrue(audit['each_gene_validated_once'])
        with patch('emfm.models.localized_program_cv.folds.linprog',return_value=type('R',(),{'success':True,'x':np.full(len(source),.5)})()):
            with self.assertRaisesRegex(RuntimeError,'integral|Integral'):balanced_folds(source,random,seed=0)

    def test_subpanel_transfer_corrects_unequal_source_column_mass(self):
        y,r,g,u,a=tiny();positions=np.array([0,2,4,6,8,10,12,14]);mass=r[positions].sum(axis=0).reshape(-1)
        train_u=u*mass;train_u/=train_u.sum();transferred=transfer_parameters(r,positions,train_u,a*3.7)
        np.testing.assert_allclose(transferred['global_pre_response_weights'],u,atol=1e-14)
        held=np.setdiff1d(np.arange(len(r)),positions);expected=a[g[held]]*(r[held].reshape(len(held),2)@u);expected/=expected.sum()
        actual=transferred['amplitudes'][g[held]]*(r[held].reshape(len(held),2)@transferred['global_pre_response_weights']);actual/=actual.sum()
        np.testing.assert_allclose(actual,expected,atol=1e-14)
        wrong=a[g[held]]*(r[held].reshape(len(held),2)@train_u);wrong/=wrong.sum();self.assertGreater(np.max(np.abs(wrong-expected)),1e-4)

    def test_training_fit_has_no_validation_input_and_predicts_local_response(self):
        y,r,g,u,a=tiny();positions=np.arange(0,16,2);held=np.arange(1,16,2);catalogue=candidate_catalogue(g)
        partitions={c['name']:c['partition'] for c in catalogue if c['eligible']}
        models,record=fit_training_models(y[positions],r,positions,partitions,seed=3)
        self.assertEqual(len(record['events']),5);self.assertTrue(all(e['fit']['converged'] for e in record['events']))
        np.testing.assert_allclose(models['local_0']['global_pre_response_weights'],u,atol=5e-5)
        expected=a[g[held]]*(r[held].reshape(len(held),2)@u);expected/=expected.sum()
        score=heldout_score(y[held],r,held,models['local_0'])
        self.assertAlmostEqual(score['loss_sum']/score['validation_counts'],-float((y[held]/y[held].sum())@np.log(expected)),places=7)
        self.assertFalse(score['validation_amplitudes_refitted'])
        self.assertNotIn('validation',inspect.signature(fit_training_models).parameters)
        with self.assertRaises(TypeError):fit_training_models(y[positions],r,positions,partitions,seed=3,validation_counts=y[held])
        before=models['local_0']['global_pre_response_weights'].copy();heldout_score(y[held]*2,r,held,models['local_0']);np.testing.assert_array_equal(before,models['local_0']['global_pre_response_weights'])

    def test_cross_gene_selection_recovers_known_local_candidate_without_truth(self):
        y,r,g,u,a=tiny();catalogue=candidate_catalogue(g);parts={c['name']:c['partition'] for c in catalogue if c['eligible']}
        folds,_=balanced_folds(g,np.random.default_rng(5).permutation(g),seed=7);scores=[]
        for fold in [0,1]:
            train=np.flatnonzero(folds!=fold);held=np.flatnonzero(folds==fold);models,_=fit_training_models(y[train],r,train,parts,seed=11+fold)
            for c in catalogue:
                if c['eligible']:scores.append({'candidate':c['name'],'fold':fold,**heldout_score(y[held],r,held,models[c['name']])})
        selected=select_model(catalogue,scores);self.assertTrue(selected['converged']);self.assertEqual(selected['selected'],'local_0')
        self.assertFalse(selected['selection_uses_proportion_truth'])
        self.assertEqual({m['validation_counts'] for m in selected['metrics']},{int(y.sum())})

    def test_zero_probability_is_infinite_proper_loss_not_clipping_or_fit_failure(self):
        r=np.full((4,2,1),.25);model={'fit':{'converged':True},'global_pre_response_weights':np.array([.4,.6]),'amplitudes':np.array([1.,0.]),'partition':np.array([0,0,1,1])}
        score=heldout_score(np.array([2,3]),r,np.array([2,3]),model)
        self.assertTrue(score['fit_converged']);self.assertEqual(score['score_status'],'infinite_proper_loss');self.assertIsNone(score['loss_sum']);self.assertFalse(score['probabilities_clipped'])
        catalogue=[{'name':'stable','eligible':True},{'name':'local_0','eligible':True}];scores=[]
        for fold in [0,1]:
            scores.append({'candidate':'stable','fold':fold,'fit_converged':True,'score_status':'finite','validation_counts':5,'loss_sum':7.})
            scores.append({'candidate':'local_0','fold':fold,**score})
        result=select_model(catalogue,scores);self.assertTrue(result['converged']);self.assertEqual(result['selected'],'stable')
        scores[-1]['fit_converged']=False;result=select_model(catalogue,scores);self.assertFalse(result['converged']);self.assertIsNone(result['selected'])

    def test_selection_numerical_tie_and_complete_denominator_guards(self):
        catalogue=[{'name':'stable','eligible':True},{'name':'local_0','eligible':True}];scores=[]
        for c in catalogue:
            for fold in [0,1]:scores.append({'candidate':c['name'],'fold':fold,'fit_converged':True,'score_status':'finite','validation_counts':10,'loss_sum':31.+(5e-8 if c['name']=='stable' else 0)})
        self.assertEqual(select_model(catalogue,scores)['selected'],'stable')
        with self.assertRaises(ValueError):select_model(catalogue,scores[:-1])
        scores[-1]['validation_counts']=11
        with self.assertRaises(ValueError):select_model(catalogue,scores)

    def test_training_raw_counts_axes_and_full_reference_are_not_silently_fixed(self):
        y,r,g,_,_=tiny();positions=np.arange(0,16,2)
        for counts,ref,pos in [(y[positions]+.1,r,positions),(y[positions],r*2,positions),(y[positions],r,np.zeros(8,dtype=int))]:
            with self.assertRaises(ValueError):fit_training_models(counts,ref,pos,{},seed=2)
        with self.assertRaises(ValueError):transfer_parameters(r,positions,np.array([.5,.6]),np.array([1.,2.]))

    def fixture(self):
        _,base,g,_,_=tiny();z=np.array([[.6,-.6],[.3,-.3],[-.2,.2],[-.7,.7]])
        reference=softmax(np.log(base)+z[g,None,:],axis=0);cases=[]
        for dataset in ['kang','baron']:
            for i in range(2):
                u=np.array([.3+.1*i,.7-.1*i]);a=np.array([2.+i,1.,1.,1.])
                contributions=np.rint(1e6*a[g,None]*reference.mean(axis=2)*u[None,:]);y=contributions.sum(axis=1);truth=contributions.sum(axis=0)/y.sum()
                free=fit_strict_free(TemplateGeneContext(y,reference,np.empty((len(y),0))))
                cases.append({'dataset':dataset,'case_id':'s'+str(i)+'|ctrl','donor':'s'+str(i),'condition':'ctrl','types':['a','b'],'observed':y,
                    'reference':reference,'truth':truth,'genes':np.arange(len(y)),'parent_free_fit':free})
        plan=json.loads(Path('configs/deconvolution-localized-program-cv-v1.json').read_text());plan.update(expected_pools=4,expected_prediction_rows=28)
        plan['datasets']={name:{'expected_pools':2,'expected_donors':2,'minimum_converged_pools':2,'required_improved_donors':2} for name in ['kang','baron']}
        return cases,plan

    def test_full_pipeline_original_controls_replay_complete_gene_scores_and_costs(self):
        cases,plan=self.fixture();prior=json.loads(Path('configs/deconvolution-program-profile-v1.json').read_text());prior.update(expected_pools=4,expected_fit_calls=24,datasets=plan['datasets'])
        with tempfile.TemporaryDirectory() as first,tempfile.TemporaryDirectory() as second,contextlib.redirect_stdout(io.StringIO()):
            run_program_profile(cases,prior,first)
            with gzip.open(Path(first)/'fit-traces.jsonl.gz','rt') as stream:
                parents={(r['dataset'],r['case_id'],r['method']):r['fit'] for r in map(json.loads,stream) if r['method'] in ['raw_free','old_log_context','program_4']}
            summary=run_localized_program_cv(cases,plan,second,parent_profile_fits=parents)
            self.assertEqual(summary['actual_prediction_rows'],28);self.assertEqual(summary['source_errors'],0)
            self.assertEqual(summary['fit_attempt_events'],summary['expected_fit_attempt_events']);self.assertEqual(summary['fit_attempt_events'],116)
            self.assertTrue(summary['all_original_parent_free_replays']);self.assertTrue(summary['all_prior_profile_control_replays']);self.assertEqual(summary['prior_profile_replay_count'],12)
            with gzip.open(Path(second)/'fold-scores.jsonl.gz','rt') as stream:scores=list(map(json.loads,stream))
            self.assertEqual(len(scores),4*2*2*5)
            self.assertEqual(len(Path(second,'predictions.jsonl').read_text().splitlines()),28)
            self.assertTrue(summary['no_new_dataset_or_observation']);self.assertTrue(summary['original_post_response_RNA_truth'])
            self.assertGreaterEqual(summary['seconds'],summary['distinct_fit_attempt_seconds'])

    def test_source_failure_retains_original_method_denominator_without_fallback(self):
        cases,plan=self.fixture()
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()),patch('emfm.evaluation.localized_program_cv.study.source_partition',side_effect=ValueError('controlled source failure')):
            summary=run_localized_program_cv(cases,plan,d)
            self.assertEqual(summary['actual_prediction_rows'],28);self.assertEqual(summary['source_errors'],4);self.assertEqual(summary['fit_attempt_events'],8)
            rows=[json.loads(line) for line in Path(d,'predictions.jsonl').read_text().splitlines()]
            failed=[r for r in rows if r['method'] not in ('raw_free','old_log_context')]
            self.assertEqual(len(failed),20);self.assertTrue(all(not r['converged'] and r['prediction'] is None for r in failed));self.assertFalse(summary['both_development_gates_pass'])

    def test_actual_entrypoint_requires_Slurm_before_any_input_read(self):
        env={k:v for k,v in os.environ.items() if k not in ('SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT')};args=[sys.executable,'scripts/localized_program_cv/run.py']
        for name in ['raw','baseline','kang','baron','pancreas','profile']:args+=['--'+name+'-input','/missing','--'+name+'-status','/missingstatus']
        args+=['--storage-root','/missing','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(args,env=env,capture_output=True,text=True);self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
