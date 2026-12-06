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
from emfm.evaluation.context_transfer import fit_anchor_context,score_profile
from emfm.evaluation.reference_capacity import split_cells,fit_pair_gene_bias,single_state_log_bias,biased_profile,run_reference_capacity
from emfm.models.shared_program_deconvolution import ProgramFitSettings

ROOT=Path(__file__).resolve().parents[1]


class ReferenceCapacityTests(unittest.TestCase):
    def test_split_is_deterministic_disjoint_and_exhaustive(self):
        indices=np.arange(11,dtype=int)
        first=split_cells(indices,seed=12,key='a|ctrl|B')
        second=split_cells(indices,seed=12,key='a|ctrl|B')
        for left,right in zip(first,second):np.testing.assert_array_equal(left,right)
        self.assertEqual([len(x) for x in first],[5,6])
        self.assertFalse(set(first[0])&set(first[1]))
        self.assertEqual(set(first[0])|set(first[1]),set(indices))
        self.assertFalse(np.array_equal(first[0],split_cells(indices,seed=12,key='b|ctrl|B')[0]))
        for bad in [[1],[1,1],[-1,2],[1.,2.]]:
            with self.assertRaises(ValueError):split_cells(bad,seed=12,key='x')

    def test_pair_conditional_root_recovers_exposure_and_shared_bias(self):
        expected=np.array([[10.,20.,30.],[20.,10.,10.]])
        bias=np.array([2.,1.,3.]);exposure=np.array([1.,2.])
        counts=expected*bias*exposure[:,None]
        fit=fit_pair_gene_bias(counts,expected,pseudocount=0,shrinkage='gamma_poisson')
        self.assertTrue(fit['converged']);self.assertFalse(fit['target_type_observations_used'])
        self.assertAlmostEqual(fit['relative_log_exposure'],np.log(2),places=11)
        np.testing.assert_allclose(fit['log_bias'],np.log(bias)-np.log(bias).mean(),atol=1e-11)
        target=np.array([5.,30.,10.]);truth=target*bias;truth/=truth.sum()
        predicted=biased_profile(target,fit['log_bias'])
        np.testing.assert_allclose(predicted,truth,atol=1e-12)
        self.assertLess(score_profile(truth,predicted),score_profile(truth,biased_profile(target,np.zeros(3))))
        self.assertGreater(score_profile(truth,biased_profile(target,-fit['log_bias'])),score_profile(truth,predicted))
        # The bias-fitting API receives neither target observations nor target labels.
        with self.assertRaises(TypeError):fit_pair_gene_bias(counts,expected,pseudocount=0,target_counts=truth)

    def test_shrinkage_protects_unsupported_genes_and_inputs_are_checked(self):
        counts=np.array([10.,0.]);expected=np.array([10.,1e-12])
        shrunk=single_state_log_bias(counts,expected,pseudocount=.5,shrinkage='gamma_poisson')
        additive=single_state_log_bias(counts,expected,pseudocount=.5,shrinkage='additive_count')
        self.assertLess(abs(shrunk[1]-shrunk[0]),1e-10)
        self.assertGreater(additive[1]-additive[0],20)
        for invalid in [np.array([-1.,1.]),np.array([np.nan,1.]),np.array([0.,0.])]:
            with self.assertRaises(ValueError):single_state_log_bias(invalid,expected,pseudocount=.5)
        with self.assertRaises(ValueError):fit_pair_gene_bias([[0.,0.],[1.,2.]],np.ones((2,2)),pseudocount=.5)
        with self.assertRaises(ValueError):fit_pair_gene_bias(np.ones((2,2)),np.ones((2,3)),pseudocount=.5)
        with self.assertRaises(ValueError):single_state_log_bias(counts,expected,pseudocount=.5,shrinkage='unknown')

    def test_convex_supporting_bound_certifies_only_empirical_score(self):
        reference=np.array([[.6,.2],[.3,.7],[.1,.1]])
        outside=np.array([10.,10.,80.]);within=outside/outside.sum()
        settings=ProgramFitSettings()
        fit=fit_anchor_context(reference[:,None,:],outside[:,None],solver='direct',settings=settings)
        lower=fit['negative_log_score_per_read']-fit['composition_frank_wolfe_gap']
        self.assertGreater(lower,score_profile(outside,within)+.1)
        self.assertLessEqual(lower,score_profile(outside,reference.mean(axis=1))+1e-10)
        inside=np.array([40.,50.,10.])
        fit=fit_anchor_context(reference[:,None,:],inside[:,None],solver='direct',settings=settings)
        lower=fit['negative_log_score_per_read']-fit['composition_frank_wolfe_gap']
        self.assertLessEqual(lower,score_profile(inside,inside/inside.sum())+1e-10)

    def fixture(self,root):
        import pandas as pd
        from scipy import sparse
        from emfm.evaluation.program_screen import run_screen
        baseline=json.loads((ROOT/'configs/deconvolution-program-screen-labeled-v2.json').read_text())
        baseline.update(expected_donors=3,minimum_source_cells=1,expected_observed_pools=6,expected_fit_calls=60,expected_prediction_rows=72,
            gene_selection={'identity_genes':3,'response_genes':3,'minimum_total':1},missing_type_policy={'mode':'exclude_exact_count','expected_excluded_cells':0})
        baseline['fit_settings']['max_iterations']=100
        plan=json.loads((ROOT/'configs/deconvolution-reference-capacity-v1.json').read_text())
        plan.update(expected_training_donors=2,expected_fit_calls=99,expected_prediction_rows=234,expected_type_queries=18,expected_capacity_certificates=36,
            expected_fit_roles={'convex_train_half':36,'convex_test_half_oracle':36,'paired_anchor_exposure':9,'single_state_anchor_bias':18},
            expected_prediction_stages={'capacity':144,'paired_bias':90},required_negative_donors=2,fit_settings=baseline['fit_settings'])
        values=[];meta=[]
        for donor in ['a','b','c']:
            for condition,data in [('ctrl',[[40,2,5,3,0],[2,40,5,3,0],[1,1,2,1,45]]),('stim',[[20,1,25,4,0],[1,20,25,4,0],[1,1,20,1,27]])]:
                for label,row in zip(['CD4 T cells','CD8 T cells','B cells'],data):
                    for _ in range(4):values.append(row);meta.append({'ind':donor,'stim':condition,'cell':label})
        counts=sparse.csr_matrix(values);metadata=pd.DataFrame(meta);output=root/'baseline';output.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):run_screen(counts,metadata,baseline,output)
        cohort=json.loads((output/'cohort.json').read_text());cases=json.loads((output/'cases.json').read_text())
        frozen={'cohort':cohort,'cases':cases,'references':{d:json.loads((output/('reference-'+d+'.json')).read_text()) for d in cohort['donors']},
            'initialization_cases':[{**c,'UMI_source_truth':c['UMI_source_proportions']} for c in cases]}
        return counts,metadata,baseline,plan,frozen

    def test_tiny_protocol_denominators_target_exclusion_and_retained_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);counts,meta,baseline,plan,frozen=self.fixture(root)
            output=root/'new';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):summary=run_reference_capacity(counts,meta,baseline,plan,frozen,output)
            self.assertEqual((summary['actual_fits'],summary['prediction_rows'],summary['type_queries'],summary['capacity_certificates']),(99,234,18,36))
            self.assertEqual(summary['fit_roles'],plan['expected_fit_roles']);self.assertEqual(summary['prediction_stages'],plan['expected_prediction_stages'])
            self.assertEqual(summary['fit_exceptions'],0);self.assertTrue(summary['oracle_diagnostic_only'])
            fits=[json.loads(line) for line in (output/'fit-traces.jsonl').read_text().splitlines()]
            for fit in fits:
                if fit['stage']=='paired_bias':self.assertNotIn(fit['target_type'],fit['anchor_types'])
            rows=[json.loads(line) for line in (output/'predictions.jsonl').read_text().splitlines()]
            self.assertTrue(all(r['oracle_diagnostic_only'] and not r['deployable_deconvolution_result'] for r in rows))
            bias=[r for r in rows if r['stage']=='paired_bias']
            self.assertEqual(len(bias),90);self.assertTrue(all('delta_vs_per_cell_baseline' in r for r in bias))
            failed=root/'failed';failed.mkdir()
            with patch('emfm.evaluation.reference_capacity.study.fit_anchor_context',side_effect=RuntimeError('controlled convex failure')),contextlib.redirect_stdout(io.StringIO()):
                summary=run_reference_capacity(counts,meta,baseline,plan,frozen,failed)
            self.assertEqual((summary['actual_fits'],summary['prediction_rows'],summary['fit_exceptions']),(99,234,72))
            certificates=json.loads((failed/'capacity-certificates.json').read_text())
            self.assertEqual(len(certificates),36);self.assertTrue(all(r['convex_test_score_lower_bound'] is None and r['empirical_convex_family_worse_than_independent_half'] is None for r in certificates))
            rows=[json.loads(line) for line in (failed/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(sum(r['negative_log_score_per_read'] is None for r in rows),72)
            with self.assertRaises(FileExistsError):run_reference_capacity(counts,meta,baseline,plan,frozen,output)

    def test_changed_parent_gene_axis_or_UMI_truth_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);counts,meta,baseline,plan,frozen=self.fixture(root)
            changed=copy.deepcopy(frozen);changed['references']['a']['selected_gene_positions']=[999]
            output=root/'bad-axis';output.mkdir()
            with self.assertRaisesRegex(ValueError,'Original gene axis'):run_reference_capacity(counts,meta,baseline,plan,changed,output)
            changed=copy.deepcopy(frozen);changed['initialization_cases'][0]['UMI_source_truth']=[.8,.1,.1]
            output=root/'bad-truth';output.mkdir()
            with self.assertRaisesRegex(ValueError,'Original observed pool'):run_reference_capacity(counts,meta,baseline,plan,changed,output)

    def test_CLI_requires_Slurm_before_actual_inputs(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/reference_capacity/run.py')]
        for prefix in ['raw','baseline','initialization']:command+=['--'+prefix+('-input' if prefix=='raw' else '-screen'),'absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('require Slurm',result.stderr)


if __name__=='__main__':unittest.main()
