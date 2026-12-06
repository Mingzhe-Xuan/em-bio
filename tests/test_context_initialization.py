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
from emfm.evaluation.context_initialization import positive_simplex,best_likelihood,build_starts,initial_candidate,run_initialization_study
from emfm.models.rna_sampling_context import RNASamplingMixture,fit_rna_sampling_mixture
from emfm.models.shared_program_deconvolution import ProgramFitSettings

ROOT=Path(__file__).resolve().parents[1]


class InitializationTests(unittest.TestCase):
    def test_seed_selection_projection_and_validation(self):
        yields=np.array([[2.,1.],[1.,3.]])
        parents=[{'fit_id':'shared_em','method':'normalized_shared_old','weights':[.6,.4],'context_weights':[[.5,.5]],'negative_log_score_per_read':3.,'RMSE':0.},
            {'fit_id':'shared_direct','method':'normalized_shared_old','weights':[.2,.8],'context_weights':[[.9,.1]],'negative_log_score_per_read':2.,'RMSE':999.},
            {'fit_id':'free_em','method':'independent_flat','weights':[.3,.7],'joint_weights':[[.1,.2],[.3,.4]],'negative_log_score_per_read':1.5},
            {'fit_id':'free_direct','method':'independent_flat','weights':[.3,.7],'joint_weights':[[.2,.1],[.2,.5]],'negative_log_score_per_read':1.6}]
        singles=[{'fit_id':'single0','weights':[.5,.5],'template_index':0,'negative_log_score_per_read':4.},
                 {'fit_id':'single1','weights':[.3,.7],'template_index':1,'negative_log_score_per_read':3.}]
        seeds=build_starts(yields,parents,singles,floor=1e-8,single_other_mass=.001)
        self.assertEqual([s['name'] for s in seeds],['uniform','old_shared','free_cell_projection','best_single_template'])
        self.assertEqual(seeds[1]['source_fit_id'],'shared_direct')
        self.assertEqual(seeds[2]['source_fit_id'],'free_em')
        self.assertEqual(seeds[3]['source_fit_id'],'single1')
        H=np.array([[.1,.2],[.3,.4]])/yields;cell=H.sum(axis=1)/H.sum();rho=H.sum(axis=0)/H.sum()
        theta=cell*(yields@rho);theta/=theta.sum()
        np.testing.assert_allclose(seeds[2]['weights'],theta,atol=1e-14,rtol=0)
        np.testing.assert_allclose(seeds[2]['context'],rho,atol=1e-14,rtol=0)
        np.testing.assert_allclose(seeds[3]['context'],[.001,.999],atol=0,rtol=0)
        for s in seeds:self.assertTrue(np.all(np.asarray(s['weights'])>0));self.assertAlmostEqual(sum(s['context']),1.)
        for bad in [[0,0],[-1,2],[np.nan,1]]:
            with self.assertRaises(ValueError):positive_simplex(bad,1e-8)
        with self.assertRaises(ValueError):build_starts(yields,parents,[],floor=1e-8,single_other_mass=.001)

    def test_selection_ignores_truth_and_failed_gates_and_initials_are_not_converged(self):
        reference=np.array([[[.6,.1],[.1,.3]],[[.2,.6],[.2,.4]],[[.2,.3],[.7,.3]]])
        model=RNASamplingMixture([10,20,30],reference,np.ones((2,2)))
        seed={'weights':np.array([.4,.6]),'context':np.array([.5,.5])}
        initial={**initial_candidate(model,seed,ProgramFitSettings()),'candidate_id':'initial'}
        self.assertFalse(initial['converged']);self.assertEqual(initial['status'],'unoptimized_initial_point')
        tied={**initial,'kind':'fit','candidate_id':'fit','converged':True}
        self.assertEqual(best_likelihood([initial,tied])['candidate_id'],'fit')
        failed={**tied,'negative_log_score_per_read':1.,'candidate_id':'lower_nll','converged':False,'RMSE':100.}
        accurate={**tied,'negative_log_score_per_read':2.,'candidate_id':'lower_error','converged':True,'RMSE':0.}
        self.assertEqual(best_likelihood([accurate,failed])['candidate_id'],'lower_nll')
        self.assertIsNone(best_likelihood([{'candidate_id':'none','weights':None,'negative_log_score_per_read':1.}]))

    def fixture(self,root):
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
        sampling=json.loads((ROOT/'configs/deconvolution-rna-sampling-context-v1.json').read_text())
        sampling.update(expected_training_donors=2,expected_pools=6,expected_fit_calls=72,expected_prediction_rows=72,fit_settings=baseline['fit_settings'])
        regression=dict(sampling,solvers=['direct'],expected_fit_calls=36,expected_prediction_rows=36,direct_simplex_adapter=True,write_exception_report=True)
        plan=json.loads((ROOT/'configs/deconvolution-context-initialization-v1.json').read_text())
        plan.update(expected_training_donors=2,expected_pools=6,expected_fit_calls=120,expected_initial_points=48,expected_prediction_rows=120,expected_imported_fits=24,
            expected_fit_roles={'single_template_seed':12,'main':96,'strict_legacy_replay':12},expected_parent_fit_calls=72,expected_regression_fit_calls=36,fit_settings=baseline['fit_settings'])
        values=[];meta=[]
        for donor in ['a','b','c']:
            for condition,data in [('ctrl',[[40,2,5,3,0],[2,40,5,3,0],[1,1,2,1,45]]),('stim',[[20,1,25,4,0],[1,20,25,4,0],[1,1,20,1,27]])]:
                for label,row in zip(['CD4 T cells','CD8 T cells','B cells'],data):values.append(row);meta.append({'ind':donor,'stim':condition,'cell':label})
        counts=sparse.csr_matrix(values);metadata=pd.DataFrame(meta)
        directories={name:root/name for name in ['baseline','coupled','sampling','regression']}
        for path in directories.values():path.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            run_screen(counts,metadata,baseline,directories['baseline'])
            cohort=json.loads((directories['baseline']/'cohort.json').read_text())
            frozen={'cohort':cohort,'cases':json.loads((directories['baseline']/'cases.json').read_text()),
                'predictions':[json.loads(line) for line in (directories['baseline']/'predictions.jsonl').read_text().splitlines()],
                'references':{d:json.loads((directories['baseline']/('reference-'+d+'.json')).read_text()) for d in cohort['donors']}}
            run_context_deconvolution(counts,metadata,baseline,coupled,frozen,directories['coupled'])
            frozen['coupled_predictions']=[json.loads(line) for line in (directories['coupled']/'predictions.jsonl').read_text().splitlines()]
            run_rna_sampling_screen(counts,metadata,baseline,sampling,frozen,directories['sampling'])
            run_rna_sampling_screen(counts,metadata,baseline,regression,frozen,directories['regression'])
        frozen['coupled_cases']=json.loads((directories['coupled']/'cases.json').read_text())
        for name in ['sampling','regression']:
            frozen[name+'_cases']=json.loads((directories[name]/'cases.json').read_text())
            frozen[name+'_fits']=[json.loads(line) for line in (directories[name]/'fit-traces.jsonl').read_text().splitlines()]
        return counts,metadata,baseline,plan,frozen

    def test_full_tiny_protocol_replays_counts_costs_and_retained_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);counts,meta,baseline,plan,frozen=self.fixture(root)
            output=root/'new';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):result=run_initialization_study(counts,meta,baseline,plan,frozen,output)
            self.assertEqual((result['actual_fits'],result['initial_points'],result['prediction_rows'],result['imported_parent_fits']),(120,48,120,24))
            self.assertEqual(result['fit_roles'],plan['expected_fit_roles']);self.assertTrue(result['all_uniform_replays_available'])
            self.assertGreater(result['imported_parent_fit_seconds'],0.)
            self.assertEqual(len(result['metrics']),4)
            rows=[json.loads(line) for line in (output/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(sum(r['prediction_role']=='main' for r in rows),96)
            self.assertEqual(sum(r['prediction_role']=='selected' for r in rows),24)
            self.assertTrue(all(not r['selection_uses_target_truth'] for r in rows))
            self.assertTrue(all(r['feasible_predictions']==6 for r in result['metrics']))
            failed_output=root/'failed';failed_output.mkdir()
            def controlled(*args,**kwargs):
                if kwargs.get('initial_weights') is not None:raise RuntimeError('controlled main fit failure')
                return fit_rna_sampling_mixture(*args,**kwargs)
            with patch('emfm.evaluation.context_initialization.study.fit_rna_sampling_mixture',side_effect=controlled),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'Uniform replay unavailable'):run_initialization_study(counts,meta,baseline,plan,frozen,failed_output)
            fits=[json.loads(line) for line in (failed_output/'fit-traces.jsonl').read_text().splitlines()]
            self.assertEqual(len(fits),120);self.assertEqual(sum(r['status']=='fit_exception' for r in fits),96)
            failed_rows=[json.loads(line) for line in (failed_output/'predictions.jsonl').read_text().splitlines()]
            selected=[r for r in failed_rows if r['prediction_role']=='selected']
            self.assertEqual(len(selected),24);self.assertTrue(all(r['selected_kind']=='initial' and not r['converged'] for r in selected))
            self.assertFalse((failed_output/'completed.json').exists())
            self.assertFalse(json.loads((failed_output/'summary.json').read_text())['all_uniform_replays_available'])
            with self.assertRaises(FileExistsError):run_initialization_study(counts,meta,baseline,plan,frozen,output)

    def test_tampered_parent_or_gene_axis_refuses_semantic_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);counts,meta,baseline,plan,frozen=self.fixture(root)
            changed=copy.deepcopy(frozen);changed['references']['a']['selected_gene_positions']=[999]
            output=root/'bad-axis';output.mkdir()
            with self.assertRaisesRegex(ValueError,'Original genes'):run_initialization_study(counts,meta,baseline,plan,changed,output)
            changed=copy.deepcopy(frozen)
            parent=next(r for r in changed['sampling_fits'] if r['case_id']=='a|ctrl' and r['method']=='constant_yield' and r['solver']=='direct')
            parent['weights']=[.8,.1,.1]
            output=root/'bad-parent';output.mkdir()
            with self.assertRaisesRegex(AssertionError,'Strict legacy weights'):run_initialization_study(counts,meta,baseline,plan,changed,output)

    def test_CLI_requires_Slurm_before_any_actual_input(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/context_initialization/run.py')]
        for prefix in ['raw','baseline','coupled','sampling','regression']:
            command+=['--'+prefix+('-input' if prefix=='raw' else '-screen'),'absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
