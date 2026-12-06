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
from emfm.data.program_benchmark import normalized_reference
from emfm.evaluation.reference_construction_audit import reference_profiles,run_reference_audit
from emfm.evaluation.program_screen import run_screen
from emfm.models.shared_program_deconvolution import ProgramReference,PreparedProgramMixture,ProgramFitSettings,fit_program_mixture

ROOT=Path(__file__).resolve().parents[1]


class ReferenceConstructionTests(unittest.TestCase):
    def test_original_normalization_equal_donors_and_total_prior_mass(self):
        raw=np.array([[[8.],[1.],[1.]],[[10.],[80.],[10.]]])
        original,audit=reference_profiles(raw,prior_kind='per_gene',prior_mass=.5)
        paired=np.stack([raw,raw],axis=1)
        old,_=normalized_reference(paired,np.arange(3),pseudocount=.5)
        np.testing.assert_array_equal(original,old)
        self.assertEqual(audit['total_prior_per_source_library'],1.5)
        total,small=reference_profiles(raw,prior_kind='total',prior_mass=.5)
        expected=((raw[0,:,0]+.5/3)/10.5+(raw[1,:,0]+.5/3)/100.5)/2
        np.testing.assert_allclose(total[:,0],expected)
        np.testing.assert_allclose(small['source_prior_fraction'][:,0],[.5/10.5,.5/100.5])
        self.assertGreater(small['source_prior_fraction'][0,0],small['source_prior_fraction'][1,0])

    def test_same_source_oracle_reconstructs_conditional_multinomial_target(self):
        components=np.array([[10.,0.],[0.,8.],[2.,3.],[3.,1.]])
        profiles,_=reference_profiles(components[None,:,:],prior_kind='total',prior_mass=1e-9)
        observed=components.sum(axis=1);truth=components.sum(axis=0)/components.sum()
        np.testing.assert_allclose(profiles@truth,observed/observed.sum(),atol=1e-10,rtol=0)
        prepared=PreparedProgramMixture(observed,ProgramReference(profiles,profiles))
        settings=ProgramFitSettings(response_bounds=(0.,0.))
        for solver in ['em','direct']:
            fit=fit_program_mixture(prepared,solver=solver,settings=settings,initial_response=0.)
            self.assertTrue(fit['converged'])
            np.testing.assert_allclose(fit['weights'],truth,atol=1e-5,rtol=0)

    def fixture(self,output):
        baseline=json.loads((ROOT/'configs/deconvolution-program-screen-labeled-v2.json').read_text())
        baseline.update(expected_donors=3,minimum_source_cells=1,expected_observed_pools=6,expected_fit_calls=60,expected_prediction_rows=72,
                        gene_selection={'identity_genes':3,'response_genes':3,'minimum_total':1},reference_pseudocount=.5,
                        missing_type_policy={'mode':'exclude_exact_count','expected_excluded_cells':0})
        baseline['fit_settings']['max_iterations']=200
        plan=json.loads((ROOT/'configs/deconvolution-reference-construction-audit-v1.json').read_text())
        plan.update(expected_pools=6,expected_fit_calls=48,expected_prediction_rows=48,fit_settings=baseline['fit_settings'])
        values=[];metadata=[]
        for donor in ['a','b','c']:
            for condition,rows in [('ctrl',[[40,2,5,3],[2,40,5,3]]),('stim',[[20,1,25,4],[1,20,25,4]])]:
                for label,row in zip(['A','B'],rows):values.append(row);metadata.append({'ind':donor,'stim':condition,'cell':label})
        counts=sparse.csr_matrix(values);metadata=pd.DataFrame(metadata)
        run_screen(counts,metadata,baseline,output)
        cohort=json.loads((output/'cohort.json').read_text())
        frozen={'cohort':cohort,'cases':json.loads((output/'cases.json').read_text()),
                'predictions':[json.loads(line) for line in (output/'predictions.jsonl').read_text().splitlines()],
                'references':{donor:json.loads((output/('reference-'+donor+'.json')).read_text()) for donor in cohort['donors']}}
        return counts,metadata,baseline,plan,frozen

    def test_end_to_end_fixed_axes_targets_baseline_replay_and_oracle_flag(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);old=root/'old';old.mkdir();new=root/'new';new.mkdir()
            counts,metadata,baseline,plan,frozen=self.fixture(old)
            summary=run_reference_audit(counts,metadata,np.array(['A','B','C','D']),baseline,plan,frozen,new)
            self.assertEqual((summary['observed_pools'],summary['actual_fits'],summary['prediction_rows']),(6,48,48))
            rows=[json.loads(line) for line in (new/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),48)
            for case_id in {r['case_id'] for r in rows}:
                targets=[r['UMI_source_truth'] for r in rows if r['case_id']==case_id]
                self.assertTrue(all(value==targets[0] for value in targets))
            for row in rows:
                self.assertEqual(row['oracle'],not row['deployable_reference'])
                if row['variant']=='training_per_gene_0p5':self.assertEqual(row['original_replay_maximum_weight_gap'],0.)
                if row['oracle']:self.assertLess(row['RMSE'],1e-5)
            bad=copy.deepcopy(frozen);bad['references']['a']['selected_gene_positions']=[999]
            reject=root/'reject';reject.mkdir()
            with self.assertRaises(ValueError):run_reference_audit(counts,metadata,np.array(['A','B','C','D']),baseline,plan,bad,reject)

    def test_actual_CLI_rejects_nonSlurm_before_reading_sources(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run([sys.executable,str(ROOT/'scripts/reference_construction_audit/run.py'),
                               '--raw-input','absent','--raw-status','absent','--baseline-screen','absent','--baseline-status','absent',
                               '--storage-root','absent','--run-id','tiny','--expected-source','a'*40],capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
