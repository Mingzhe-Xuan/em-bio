import unittest
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from scipy.special import softmax
from emfm.models.program_profile import ProgramProfile,fit_program_profile,source_partition,matched_random_partition
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.evaluation.program_profile import run_program_profile


def tiny():
    r=np.array([[.7,.1],[.1,.2],[.05,.1],[.15,.6]])
    groups=np.array([0,0,1,1]);w=np.array([.3,.7]);a=np.array([8.,.2])
    counts=np.rint(10_000_000*a[groups]*(r@w))
    physical=w*(a@np.stack([r[groups==j].sum(axis=0) for j in range(2)]));physical/=physical.sum()
    return counts,r,groups,w,physical


class ProgramProfileTests(unittest.TestCase):
    def test_profile_group_masses_preserve_post_response_RNA_target(self):
        y,r,g,w,truth=tiny();p=ProgramProfile(y,r,g);answer=p.evaluate(w)
        np.testing.assert_allclose(answer['type_RNA_weights'],truth,atol=1e-12)
        self.assertGreater(abs(truth[0]-w[0]),.2)
        np.testing.assert_allclose(np.bincount(g,weights=answer['probability']),p.group_fraction,atol=1e-14)
        np.testing.assert_allclose(answer['probability'].sum(),1.,atol=1e-14)
        profiles=answer['group_amplitudes'][g,None]*r/answer['component_yields'][None,:]
        np.testing.assert_allclose(profiles@answer['post_response_weights'],answer['probability'],atol=1e-14)
        np.testing.assert_allclose(profiles.sum(axis=0),1.,atol=1e-14)
        fixed=p.group_fraction>0
        self.assertAlmostEqual(answer['full_profiled_NLL'],answer['objective']-p.group_fraction[fixed]@np.log(p.group_fraction[fixed]),places=12)

    def test_profile_score_finite_difference_and_three_start_recovery(self):
        y,r,g,w,truth=tiny();p=ProgramProfile(y,r,g);candidate=np.array([.4,.6]);h=1e-6
        numeric=(p.evaluate(candidate+[h,-h])['objective']-p.evaluate(candidate+[-h,h])['objective'])/(2*h)
        gradient=p.evaluate(candidate)['gradient'];self.assertAlmostEqual(numeric,gradient[0]-gradient[1],places=8)
        fit=fit_program_profile(p,[np.array([.1,.9]),np.array([.5,.5]),np.array([.9,.1])])
        self.assertTrue(fit['converged'],fit['status']);np.testing.assert_allclose(fit['weights'],truth,atol=1e-6)
        np.testing.assert_allclose(fit['pre_response_component_weights'],w,atol=1e-6)
        self.assertFalse(fit['global_optimum_certified']);self.assertFalse(fit['novel_likelihood_claim'])
        self.assertEqual(len(fit['trials']),3)

    def test_single_group_reduces_original_count_MLE_without_changing_truth(self):
        y,r,_,_,_=tiny();p=ProgramProfile(y,r,np.zeros(4,dtype=int));start=np.array([.5,.5])
        fit=fit_program_profile(p,[start]);old=fit_strict_free(TemplateGeneContext(y,r[:,:,None],np.empty((4,0))))
        self.assertTrue(fit['converged']);self.assertTrue(old['converged'])
        np.testing.assert_allclose(fit['weights'],old['weights'],atol=2e-6)
        self.assertAlmostEqual(fit['negative_log_score_per_read'],old['negative_log_score_per_read'],places=11)
        np.testing.assert_allclose(fit['weights'],fit['pre_response_component_weights'],atol=1e-14)

    def test_singleton_groups_have_no_type_information_and_are_rejected(self):
        y,r,_,_,_=tiny();p=ProgramProfile(y,r,np.arange(4));fit=fit_program_profile(p,[np.array([.5,.5])])
        self.assertFalse(fit['locally_type_identified']);self.assertFalse(fit['converged']);self.assertEqual(fit['conditional_rank'],0)
        self.assertAlmostEqual(p.evaluate(np.array([.2,.8]))['objective'],p.evaluate(np.array([.8,.2]))['objective'],places=12)

    def test_source_grouping_uses_reference_only_and_matched_random_sizes(self):
        rng=np.random.default_rng(6);base=rng.normal(size=(12,3));z=rng.normal(size=(4,4));z-=z.mean(axis=1,keepdims=True)
        truth=np.repeat(np.arange(4),3);reference=softmax(base[:,:,None]+z[truth,None,:],axis=0)
        first,audit=source_partition(reference,4);repeat,_=source_partition(reference.copy(),4)
        np.testing.assert_array_equal(first,repeat);self.assertFalse(audit['target_used'])
        for j in range(4):self.assertEqual(len(np.unique(first[truth==j])),1)
        random=matched_random_partition(first,seed=37);np.testing.assert_array_equal(np.bincount(first),np.bincount(random))
        self.assertTrue(audit['clusters_are_not_named_biological_pathways'])
        with self.assertRaises(TypeError):source_partition(reference,4,target_counts=np.ones(12))

    def test_component_template_marginalization_and_zero_group_mass(self):
        y,r,g,w,_=tiny();reference=np.stack([r,r],axis=2);p=ProgramProfile(y,reference,g);joint=np.array([.15,.15,.35,.35])
        answer=p.evaluate(joint);single=ProgramProfile(y,r,g).evaluate(w)
        np.testing.assert_allclose(answer['type_RNA_weights'],single['type_RNA_weights'])
        self.assertTrue(p.local_type_identification(joint)['locally_type_identified'])
        self.assertFalse(p.local_type_identification(joint)['full_source_weight_identification'])
        y=y.copy();y[g==1]=0;zero=ProgramProfile(y,r,g).evaluate(w)
        self.assertTrue(np.isfinite(zero['full_profiled_NLL']));self.assertEqual(zero['group_amplitudes'][1],0.)

    def test_inputs_reject_inferred_counts_bad_axes_and_degenerate_source_groups(self):
        y,r,g,_,_=tiny()
        for bad in [(y+.2,r,g),(y,r*2,g),(y,r,np.array([0,0,3,3])),(y,r,np.zeros(3,dtype=int))]:
            with self.assertRaises(ValueError):ProgramProfile(*bad)
        reference=np.tile(r[:,:,None],(1,1,3))
        with self.assertRaisesRegex(ValueError,'distinct'):source_partition(reference,2)

    def test_complete_original_fixture_pipeline_denominators_replay_and_source_failures(self):
        from test_reference_decomposition import ReferenceDecompositionTests
        cases,_=ReferenceDecompositionTests().cases()
        plan=json.loads(Path('configs/deconvolution-program-profile-v1.json').read_text());plan.update(expected_pools=8,expected_fit_calls=48)
        plan['datasets']={'kang':{'expected_pools':4,'expected_donors':2,'minimum_converged_pools':4,'required_improved_donors':2},'baron':{'expected_pools':4,'expected_donors':4,'minimum_converged_pools':4,'required_improved_donors':3}}
        plan['fit_settings']['max_iterations']=100
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            summary=run_program_profile(cases,plan,d)
            self.assertEqual(summary['actual_fits'],48);self.assertEqual(summary['actual_prediction_rows'],48);self.assertEqual(summary['source_partition_attempts'],24)
            self.assertTrue(summary['all_parent_free_replays']);self.assertEqual(summary['source_partition_failures'],8)
            self.assertEqual(len(Path(d,'predictions.jsonl').read_text().splitlines()),48)
            self.assertEqual(len(summary['development_gates']),2);self.assertFalse(summary['both_development_gates_pass'])
            self.assertTrue(summary['same_post_response_RNA_truth']);self.assertFalse(summary['new_observed_channels'])
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()),__import__('unittest.mock').mock.patch('emfm.evaluation.program_profile.study.source_partition',side_effect=ValueError('controlled source failure')):
            failed=run_program_profile(cases,plan,d)
            self.assertEqual(failed['actual_prediction_rows'],48);self.assertEqual(failed['source_partition_failures'],24);self.assertEqual(failed['fit_exceptions'],32)
            self.assertFalse(failed['both_development_gates_pass'])

    def test_real_CLI_requires_Slurm_before_data_and_original_case_count(self):
        env={k:v for k,v in os.environ.items() if k not in ('SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT')}
        args=[sys.executable,'scripts/program_profile/run.py']
        for name in ['raw','baseline','kang','baron','pancreas']:args+=['--'+name+'-input','/noinput','--'+name+'-status','/nostatus']
        args+=['--storage-root','/nostorage','--run-id','tiny','--expected-source','a'*40]
        r=subprocess.run(args,capture_output=True,text=True,env=env);self.assertEqual(r.returncode,2);self.assertIn('requires Slurm',r.stderr)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'Complete original'):run_program_profile([],json.loads(Path('configs/deconvolution-program-profile-v1.json').read_text()),d)


if __name__=='__main__':unittest.main()
