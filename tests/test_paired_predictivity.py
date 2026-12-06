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
from scipy import sparse
from scipy.special import softmax
from emfm.models.paired_predictivity import source_pair,predict_profiles
from emfm.models.source_precision import heldout_score
from emfm.evaluation.paired_predictivity import run_paired_predictivity
from emfm.evaluation.paired_predictivity.inputs import prepare_paired_cases
from emfm.evaluation.paired_predictivity.summary import summarize
import test_type_response_capacity as old_inputs

ROOT=Path(__file__).resolve().parents[1]


class PairedPredictivityTests(unittest.TestCase):
    def training(self):
        baseline=np.array([[.22,.12],[.13,.23],[.19,.09],[.11,.21],[.2,.2],[.15,.15]])
        u=np.array([.7,-.7,0.,0.,0.,0.]);z=np.array([-1.5,-.5,.5,1.5])
        first=3*np.round(100000*softmax(np.log(baseline)[:,:,None]+u[:,None,None]*z[None,None,:],axis=0))
        rotation=np.array([2,3,0,1,4,5]);second=first[rotation]
        return np.stack([first,second])

    def test_joint_covariance_conditional_maps_and_reverse_inverse_pairing(self):
        rng=np.random.default_rng(8);effects=[]
        for _ in range(2):
            value=rng.normal(size=(6,4));value-=value.mean(axis=1,keepdims=True);value-=value.mean(axis=0,keepdims=True);effects.append(value)
        fit={'means':[np.zeros((6,2))]*2,'effects':effects,'inverses':[np.linalg.pinv(v) for v in effects],
             'permutation':np.roll(np.arange(4),1),'pseudocount':.5,'gamma':.5,'audit':{'eligible':True}}
        x=np.tile(np.array([2,4,8,16,32,64])[:,None],(1,2));wrong=np.roll(effects[1],1,axis=1)
        cov0,cov1=effects[0]@effects[0].T/3,effects[1]@effects[1].T/3
        cross=effects[0]@wrong.T/3
        joint=np.block([[cov0,.5*cross],[.5*cross.T,cov1]])
        self.assertGreater(np.linalg.eigvalsh(joint).min(),-1e-12)
        np.testing.assert_allclose(wrong@wrong.T/3,cov1,atol=1e-13)
        for state in [0,1]:
            probabilities,prediction=predict_profiles(fit,state,x);common=prediction['oracle_input_common']
            expected=.5*(cross.T@np.linalg.pinv(cov0)@common if state==0 else cross@np.linalg.pinv(cov1)@common)
            np.testing.assert_allclose(prediction['mismatch_half'],expected,atol=1e-12)
            for p in probabilities.values():np.testing.assert_allclose(p.sum(axis=0),1.,atol=1e-14)

    def test_rotated_paired_source_signal_beats_static_shrinkage_and_mismatched_counts(self):
        train=self.training();fit=source_pair(train,pseudocount=.5);self.assertTrue(fit['audit']['eligible'])
        np.testing.assert_allclose(fit['effects'][1],fit['effects'][0][[2,3,0,1,4,5]],atol=1e-14)
        x,y=train[0,:,:,2],train[1,:,:,2];profiles,_=predict_profiles(fit,0,x)
        losses={name:np.mean([heldout_score(y[:,k],p[:,k],x[:,k])['nll_per_read'] for k in range(2)]) for name,p in profiles.items()}
        for control in ['no_coupling','stable_copy','stable_half','mismatch_half']:self.assertLess(losses['paired_half'],losses[control])

    def test_zero_source_rank_and_raw_input_gates_do_not_invent_a_map(self):
        training=np.full((2,6,2,4),50);fit=source_pair(training,pseudocount=.5)
        self.assertFalse(fit['audit']['eligible']);profiles,_=predict_profiles(fit,0,np.ones((6,2)))
        self.assertEqual(set(profiles),{'no_coupling','stable_copy','stable_half'})
        for bad in [training+.1,training[:,:,:,:1],-training,np.zeros_like(training)]:
            with self.assertRaises(ValueError):source_pair(bad,pseudocount=.5)
        for gamma in [0.,1.,-1.]:
            with self.assertRaises(ValueError):source_pair(training,pseudocount=.5,gamma=gamma)
        for bad in [np.ones((5,2)),np.zeros((6,2)),np.ones((6,2))+.1]:
            with self.assertRaises(ValueError):predict_profiles(fit,0,bad)

    def test_validation_state_is_not_a_fit_argument_or_mutation_path(self):
        source=source_pair(self.training(),pseudocount=.5);x=self.training()[0,:,:,2];validation=self.training()[1,:,:,2].copy()
        first,prediction=predict_profiles(source,0,x)
        with self.assertRaises(TypeError):predict_profiles(source,0,x,validation=validation)
        before=heldout_score(validation[:,0],first['paired_half'][:,0],x[:,0])['nll_per_read'];validation[0,0]+=100000
        repeat,after=predict_profiles(source,0,x)
        for name in first:np.testing.assert_array_equal(first[name],repeat[name])
        np.testing.assert_array_equal(prediction['paired_half'],after['paired_half'])
        self.assertNotEqual(before,heldout_score(validation[:,0],repeat['paired_half'][:,0],x[:,0])['nll_per_read'])

    def test_original_paired_recipe_replays_reference_pool_truth_and_parent_free(self):
        with tempfile.TemporaryDirectory() as temporary:
            args=old_inputs.TypeResponseCapacityTests().original_inputs(Path(temporary))[:5];cases=prepare_paired_cases(*args)
            self.assertEqual(len(cases),3)
            for c in cases:
                self.assertNotIn(c['donor'],c['training_donors']);self.assertTrue(c['all_original_replays']);self.assertEqual(c['training_counts'].shape[0],2)
                self.assertEqual(c['states'],args[3]['condition_order']);self.assertEqual(len(c['target_cells']),2)
            for mutation,message in [(lambda p:p['a|ctrl']['case'].update(UMI_source_truth=[.9,.05,.05]),'Original observed'),
                    (lambda p:p['a|ctrl']['audit'].update(selected_gene_positions=[999]),'Original training'),
                    (lambda p:p['a|ctrl']['audit'].update(mean_reference=np.zeros_like(p['a|ctrl']['audit']['mean_reference'])),'Original training'),
                    (lambda p:p['a|ctrl']['free'].update(negative_log_score_per_read=0.),'Original free')]:
                changed=list(args);changed[4]=copy.deepcopy(args[4]);mutation(changed[4])
                with self.assertRaisesRegex(ValueError,message):prepare_paired_cases(*changed)

    def cases(self):
        plan=json.loads((ROOT/'configs/deconvolution-paired-predictivity-v1.json').read_text());plan.update(expected_donors=2,expected_types=2,split_seeds=[7],expected_source_audits=4,
            expected_split_audits=4,expected_prediction_attempts=16,expected_score_rows=160,expected_rows_per_pseudocount_direction=40,required_improved_donors=1)
        training=self.training();cases=[]
        for i in range(2):
            target=[[sparse.csr_matrix(np.tile(training[state,:,k,i+2]/3,(6,1))) for k in range(2)] for state in range(2)]
            cases.append({'case_id':'q'+str(i),'donor':'q'+str(i),'states':['ctrl','stim'],'types':['a','b'],'genes':np.arange(6),'training_counts':training,
                'training_donors':['t0','t1','t2','t3'],'target_cells':target,'target_cell_audits':[{'state':s} for s in ['ctrl','stim']],'all_original_replays':True})
        return cases,plan

    def test_complete_pipeline_denominators_source_splits_and_score_failures(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/'good';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):result=run_paired_predictivity(cases,plan,output)
            self.assertEqual((result['actual_score_rows'],result['source_audits'],result['eligible_source_audits'],result['query_split_audits'],result['prediction_attempts']),(160,4,4,4,16))
            self.assertEqual((result['source_exceptions'],result['prediction_exceptions'],result['score_exceptions']),(0,0,0));self.assertGreater(result['source_seconds'],0)
            self.assertTrue(all(m['valid_rows']==m['rows'] for m in result['metrics']));self.assertFalse(result['bulk_deconvolution_accuracy_claim'])
            with gzip.open(output/'scores.jsonl.gz','rt',encoding='utf-8') as stream:rows=[json.loads(line) for line in stream]
            self.assertEqual(len(rows),160);self.assertTrue(all(r['oracle_query_type_labels_used'] and not r['validation_counts_enter_fit'] for r in rows))
            source_bad=root/'source-bad';source_bad.mkdir()
            with patch('emfm.evaluation.paired_predictivity.study.source_pair',side_effect=RuntimeError('controlled')),contextlib.redirect_stdout(io.StringIO()):failed=run_paired_predictivity(cases,plan,source_bad)
            self.assertEqual((failed['actual_score_rows'],failed['source_exceptions'],failed['prediction_exceptions']),(160,4,16));self.assertFalse(failed['all_primary_capacity_gates_pass'])
            split_bad=root/'split-bad';split_bad.mkdir()
            with patch('emfm.evaluation.paired_predictivity.study.split_cells',side_effect=ValueError('controlled')),contextlib.redirect_stdout(io.StringIO()):failed=run_paired_predictivity(cases,plan,split_bad)
            self.assertEqual((failed['actual_score_rows'],failed['query_split_failures'],failed['prediction_exceptions']),(160,4,16));self.assertFalse(failed['all_primary_capacity_gates_pass'])
            score_bad=root/'score-bad';score_bad.mkdir()
            def invalid(source,state,counts):
                probabilities,predictions=predict_profiles(source,state,counts);probabilities['paired_half']=np.zeros_like(counts,dtype=float);return probabilities,predictions
            with patch('emfm.evaluation.paired_predictivity.study.predict_profiles',side_effect=invalid),contextlib.redirect_stdout(io.StringIO()):failed=run_paired_predictivity(cases,plan,score_bad)
            self.assertEqual((failed['actual_score_rows'],failed['score_exceptions']),(160,32));self.assertFalse(failed['all_primary_capacity_gates_pass'])
            with self.assertRaises(FileExistsError):run_paired_predictivity(cases,plan,output)

    def test_reverse_secondary_cannot_rescue_primary_and_repeated_rows_are_not_donors(self):
        _,plan=self.cases();plan.update(source_pseudocounts=[.5],expected_rows_per_pseudocount_direction=20)
        rows=[]
        for direction in ['forward','reverse']:
            for method in plan['methods']:
                for donor,number in [('q0',3),('q1',1)]:
                    loss=(3. if direction=='forward' else 1.) if method=='paired_half' else 2.
                    for _ in range(number):rows.append({'pseudocount':.5,'direction':direction,'method':method,'donor':donor,'valid':True,'nll_per_read':loss,'KL_per_read':loss})
        result=summarize(rows,[{'donor':d,'pseudocount':.5,'eligible':True} for d in ['q0','q1']],plan)
        self.assertFalse(result['all_primary_capacity_gates_pass']);self.assertTrue(next(g for g in result['capacity_gates'] if not g['primary'])['passes_capacity_gate'])
        self.assertTrue(all(len(m['donors'])==2 for m in result['metrics']))

    def test_unique_donors_original_axes_query_exclusion_and_Slurm_source_guards(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError,'unique paired'):run_paired_predictivity([cases[0],cases[0]],plan,temporary)
            changed=copy.deepcopy(cases);changed[0]['training_donors'][0]='q0'
            with self.assertRaisesRegex(ValueError,'whole query'):run_paired_predictivity(changed,plan,temporary)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/paired_predictivity/run.py')]
        for prefix in ['raw','baseline','kang','reliability']:command+=['--'+prefix+'-input','absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',env=env);self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)
        env.update(SLURM_JOB_ID='fixture',EMFM_JOB_SOURCE_COMMIT='b'*40)
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',env=env);self.assertEqual(result.returncode,1);self.assertIn('Exact submitted source',result.stderr)


if __name__=='__main__':unittest.main()
