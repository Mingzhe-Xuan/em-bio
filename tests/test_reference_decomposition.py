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
import test_template_context_validation as strict_tests
import test_baron_context_validation as baron_tests
from emfm.data.program_benchmark import paired_training_counts,choose_genes,observed_pool
from emfm.data.baron_pancreas.benchmark import training_reference
from emfm.models.reference_decomposition import decompose_reference
from emfm.models.gene_context import context_bases
from emfm.models.template_gene_context import TemplateGeneContext,fit_template_gene_context
from emfm.models.template_gene_context.ecme import fit_strict_free,fit_template_ecme
from emfm.evaluation.reference_decomposition import run_reference_decomposition
from emfm.evaluation.reference_decomposition.inputs import prepare_cases

ROOT=Path(__file__).resolve().parents[1]


class ReferenceDecompositionTests(unittest.TestCase):
    def source(self):
        base=np.full((7,3),.03);base[:3]+=.7*np.eye(3);base[3:]+=.05;base/=base.sum(axis=0)
        direction=np.array([-.5,.1,.4,1.,-.3,-.8,.1]);z=np.array([-.5,.1,.4])
        return softmax(np.log(base)[:,:,None]+direction[:,None,None]*z[None,None,:],axis=0)

    def test_common_only_collapses_templates_reconstructs_raw_and_preserves_type_residual(self):
        raw=self.source();refs,audit=decompose_reference(raw);common=audit['common_log_deviation']
        np.testing.assert_array_equal(refs['raw'],raw)
        np.testing.assert_allclose(refs['residual'],np.repeat(refs['residual'][:,:,:1],3,axis=2),atol=1e-14)
        np.testing.assert_allclose(softmax(np.log(refs['residual'])+common[:,None,:],axis=0),raw,atol=1e-14)
        self.assertTrue(audit['mismatch_is_derangement']);self.assertFalse(audit['target_expression_used'])
        np.testing.assert_array_equal(np.sort(common,axis=1),np.sort(common[:,audit['mismatch_training_donor_permutation']],axis=1))
        self.assertGreater(np.linalg.norm(refs['mismatched']-refs['residual']),.1)
        perturbed=softmax(np.log(raw)+np.random.default_rng(4).normal(0,.1,raw.shape),axis=0);refs,audit=decompose_reference(perturbed)
        residual=np.log(refs['residual']);residual-=residual.mean(axis=2,keepdims=True);residual-=residual.mean(axis=0,keepdims=True)
        np.testing.assert_allclose(residual.mean(axis=1),0.,atol=1e-14)
        self.assertGreater(np.linalg.norm(residual),.1)
        for bad in [np.zeros_like(raw),raw[:,:,:1],raw*2]:
            with self.assertRaises(ValueError):decompose_reference(bad)

    def test_residual_model_identified_type_recovery_ECME_direct_and_monotonicity(self):
        raw=self.source();refs,_=decompose_reference(raw);bases,_=context_bases(raw,sign_seed=1);basis=bases['mean_log_covariance']
        self.assertEqual(basis.shape[1],1)
        generator=TemplateGeneContext(np.ones(7),refs['residual'],basis);joint=np.repeat(np.array([.2,.3,.5])/3,3);beta=np.array([.3])
        model=TemplateGeneContext(1e7*generator.evaluate(joint,beta)['probability'],refs['residual'],basis)
        ecme=fit_template_ecme(model);direct=fit_template_gene_context(model,solver='direct')
        self.assertTrue(ecme['converged']);self.assertTrue(direct['converged'])
        self.assertTrue(np.all(np.diff(ecme['objective_history_per_read'])<=1e-10))
        self.assertAlmostEqual(ecme['penalized_objective_per_read'],direct['penalized_objective_per_read'],places=9)
        np.testing.assert_allclose(ecme['weights'],[.2,.3,.5],atol=1e-5)
        self.assertTrue(ecme['linearized_type_invariant_over_data_nullspace'])

    def cases(self):
        plan=json.loads((ROOT/'configs/deconvolution-reference-decomposition-v1.json').read_text())
        plan.update(expected_pools=8,expected_fit_calls=64,expected_prediction_rows=64)
        plan['datasets']={'kang':{'expected_pools':4,'minimum_converged_pools':4,'required_improved_donors':2},'baron':{'expected_pools':4,'minimum_converged_pools':4,'required_improved_donors':3}}
        plan['fit_settings']['max_iterations']=100;cases=[];raw=self.source();refs,_=decompose_reference(raw);bases,_=context_bases(raw,sign_seed=1)
        for dataset in plan['datasets']:
            for index in range(4):
                donor='d'+str(index//2 if dataset=='kang' else index);condition=['ctrl','stim'][index%2] if dataset=='kang' else 'unpaired_baseline'
                joint=np.repeat(np.array([.2,.3,.5])/3,3);generator=TemplateGeneContext(np.ones(7),refs['residual'],bases['mean_log_covariance'])
                observed=np.round(5000*generator.evaluate(joint,np.array([.1*index]))['probability'])
                parent=fit_strict_free(TemplateGeneContext(observed,raw,np.empty((7,0))))
                cases.append({'dataset':dataset,'case_id':donor+'|'+condition,'donor':donor,'condition':condition,'types':['a','b','c'],
                    'observed':observed,'reference':raw,'truth':np.array([.2,.3,.5]),'genes':np.arange(7),'training_audit':{'target_expression_used':False},'parent_free_fit':parent})
        return cases,plan

    def test_complete64_attempts_replays_paid_seeds_failure_denominators_and_no_independent_claim(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'new';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):summary=run_reference_decomposition(cases,plan,output)
            self.assertEqual((summary['actual_fits'],summary['prediction_rows'],summary['new_paid_family_seeds']),(64,64,24));self.assertEqual(summary['fit_exceptions'],0)
            self.assertTrue(summary['all_parent_free_replays']);self.assertFalse(summary['independent_validation_claim']);self.assertEqual(len(summary['metrics']),16)
            self.assertEqual(len(summary['development_gates']),2);self.assertTrue(all(len(g['donors_improved_vs_controls'])==5 for g in summary['development_gates']))
            failed=Path(temporary)/'failed';failed.mkdir()
            with patch('emfm.evaluation.reference_decomposition.study.fit_strict_free',side_effect=RuntimeError('controlled failure')),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'strict family seeds unavailable'):run_reference_decomposition(cases,plan,failed)
            result=json.loads((failed/'summary.json').read_text());self.assertEqual((result['actual_fits'],result['prediction_rows'],result['fit_exceptions']),(64,64,64));self.assertFalse(result['both_development_gates_pass'])
            with self.assertRaises(FileExistsError):run_reference_decomposition(cases,plan,output)
            bad=copy.deepcopy(cases);bad[0]['parent_free_fit']['negative_log_score_per_read']+=1
            replay=Path(temporary)/'replay';replay.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'Parent free replay'):run_reference_decomposition(bad,plan,replay)

    def test_both_original_input_recipes_and_changed_truth_panel_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            counts,meta,baseline,_,frozen=strict_tests.StrictTemplateValidationTests().fixture(Path(temporary))
            kang={r['case_id']:{'case':r,'audit':frozen['template_audits'][r['case_id']],
                'free':next(f for f in frozen['free_fits'] if f['case_id']==r['case_id'])} for r in frozen['template_cases']}
            bc,bm,bp,_=baron_tests.BaronContextValidationTests().fixture();baron={}
            for donor in bp['donors']:
                ref,genes,audit=training_reference(bc,bm['donor'],bm['cell_type'],held_out=donor,types=bp['types'],**bp['gene_selection'],pseudocount=bp['reference_pseudocount'])
                observed,truth=observed_pool(bc,[np.flatnonzero((bm['donor'].to_numpy()==donor)&(bm['cell_type'].to_numpy()==label)) for label in bp['types']],genes)
                key=donor+'|unpaired_baseline';baron[key]={'audit':{**audit,'reference':ref},'case':{'types':bp['types'],'observed_UMIs':int(observed.sum()),'UMI_source_truth':truth['UMI_source_proportions']},'free':{}}
            args=(counts,meta,baseline,frozen['cohort'],kang,bc,bm,bp,baron)
            cases=prepare_cases(*args);self.assertEqual(len(cases),10)
            changed=copy.deepcopy(kang);changed['a|ctrl']['case']['UMI_source_truth']=[.9,.05,.05]
            with self.assertRaisesRegex(ValueError,'Original observed'):prepare_cases(counts,meta,baseline,frozen['cohort'],changed,bc,bm,bp,baron)
            changed=copy.deepcopy(baron);changed['human1|unpaired_baseline']['audit']['selected_gene_positions']=[999]
            with self.assertRaisesRegex(ValueError,'pancreas reference/panel'):prepare_cases(counts,meta,baseline,frozen['cohort'],kang,bc,bm,bp,changed)

    def test_nonSlurm_and_unique_case_guards(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError,'unique original pools'):run_reference_decomposition(cases[:-1]+[cases[0]],plan,temporary)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/reference_decomposition/run.py')]
        for prefix in ['raw','baseline','kang','baron','pancreas']:command+=['--'+prefix+'-input','absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,env=env);self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
