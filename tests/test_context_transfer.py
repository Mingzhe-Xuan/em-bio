import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
from scipy import sparse
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.evaluation.context_transfer import fit_anchor_context,score_profile,target_profiles_by_alignment,run_context_transfer
from emfm.evaluation.program_screen import run_screen

ROOT=Path(__file__).resolve().parents[1]


class ContextTransferTests(unittest.TestCase):
    def test_predictive_context_and_marginal_preserving_alignment_control(self):
        anchor=np.array([[.8,.1],[.1,.8],[.1,.1]])[:,None,:]
        target=np.array([[.1,.1],[.1,.8],[.8,.1]])
        observed=np.array([[625.],[275.],[100.]])
        fit=fit_anchor_context(anchor,observed,solver='direct',settings=ProgramFitSettings())
        np.testing.assert_allclose(fit['weights'],[.75,.25],atol=1e-5,rtol=0)
        predictions=target_profiles_by_alignment(target,fit['weights'])
        actual=np.array([100.,275.,625.])
        self.assertLess(score_profile(actual,predictions['aligned']),score_profile(actual,target.mean(axis=1)))
        self.assertLess(score_profile(actual,predictions['aligned']),score_profile(actual,predictions['shift_1']))
        for value in predictions.values():self.assertAlmostEqual(value.sum(),1.)
        np.testing.assert_array_equal(np.roll(target,1,axis=1).mean(axis=1),target.mean(axis=1))

    def test_target_changes_do_not_enter_anchor_fit_and_wrong_context_can_harm(self):
        anchor=np.array([[.8,.1],[.1,.8],[.1,.1]])[:,None,:]
        observed=np.array([[625.],[275.],[100.]])
        target=np.array([[.1,.1],[.1,.8],[.8,.1]])
        before=fit_anchor_context(anchor,observed,solver='em',settings=ProgramFitSettings())
        wrong_target=np.array([100.,625.,275.])
        after=fit_anchor_context(anchor,observed,solver='em',settings=ProgramFitSettings())
        np.testing.assert_array_equal(before['weights'],after['weights'])
        prediction=target_profiles_by_alignment(target,after['weights'])['aligned']
        self.assertGreater(score_profile(wrong_target,prediction),score_profile(wrong_target,target.mean(axis=1)))

    def test_invalid_reference_or_score_is_rejected(self):
        with self.assertRaises(ValueError):target_profiles_by_alignment(np.array([[.9,.1],[.1,.9]]),[.5,.6])
        with self.assertRaises(ValueError):score_profile([0,0],[.5,.5])
        with self.assertRaises(ValueError):fit_anchor_context(np.ones((2,1,2)),np.ones((2,1)),solver='em',settings=ProgramFitSettings())

    def test_tiny_full_denominators_null_context_and_target_exclusion(self):
        baseline=json.loads((ROOT/'configs/deconvolution-program-screen-labeled-v2.json').read_text())
        baseline.update(expected_donors=3,minimum_source_cells=1,expected_observed_pools=6,expected_fit_calls=60,expected_prediction_rows=72,
            gene_selection={'identity_genes':3,'response_genes':3,'minimum_total':1},missing_type_policy={'mode':'exclude_exact_count','expected_excluded_cells':0})
        baseline['fit_settings']['max_iterations']=100
        plan=json.loads((ROOT/'configs/deconvolution-context-transfer-v1.json').read_text())
        plan.update(expected_training_donors=2,expected_target_type_cases=18,expected_anchor_cases=30,expected_fit_calls=96,
                    expected_uniform_rows=18,expected_oracle_rows=36,expected_transfer_rows=120,expected_prediction_rows=174,
                    fit_settings=baseline['fit_settings'])
        values=[];meta=[]
        for donor in ['a','b','c']:
            for condition,data in [('ctrl',[[40,2,5,3,0],[2,40,5,3,0],[1,1,2,1,45]]),('stim',[[20,1,25,4,0],[1,20,25,4,0],[1,1,20,1,27]])]:
                for label,row in zip(['CD4 T cells','CD8 T cells','B cells'],data):values.append(row);meta.append({'ind':donor,'stim':condition,'cell':label})
        counts=sparse.csr_matrix(values);metadata=pd.DataFrame(meta)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);old=root/'old';old.mkdir();new=root/'new';new.mkdir()
            run_screen(counts,metadata,baseline,old)
            cohort=json.loads((old/'cohort.json').read_text())
            frozen={'cohort':cohort,'cases':json.loads((old/'cases.json').read_text()),
                    'references':{d:json.loads((old/('reference-'+d+'.json')).read_text()) for d in cohort['donors']}}
            result=run_context_transfer(counts,metadata,baseline,plan,frozen,new)
            self.assertEqual((result['target_type_queries'],result['anchor_cases'],result['actual_fits'],result['prediction_rows']),(18,30,96,174))
            rows=[json.loads(line) for line in (new/'predictions.jsonl').read_text().splitlines()]
            for row in rows:
                self.assertEqual(row['target_type_used_for_fit'],row['recipe']=='target_oracle')
                if row['recipe'] in plan['anchor_recipes']:
                    self.assertNotIn(row['target_type'],row['anchor_types'])
                    self.assertAlmostEqual(row['delta_vs_uniform'],0.,places=12)
            self.assertTrue(result['no_deployable_cell_fraction_result'])

    def test_CLI_refuses_actual_execution_without_Slurm(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,str(ROOT/'scripts/context_transfer/run.py'),'--raw-input','absent','--raw-status','absent',
                               '--baseline-screen','absent','--baseline-status','absent','--storage-root','absent','--run-id','tiny','--expected-source','a'*40],
                                capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
