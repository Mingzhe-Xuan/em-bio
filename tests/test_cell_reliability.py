import contextlib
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
from emfm.models.cell_reliability import common_effect,cross_half_bases
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.evaluation.cell_reliability import run_cell_reliability

ROOT=Path(__file__).resolve().parents[1]


def centered(x):return x-x.mean(axis=0,keepdims=True)-x.mean(axis=1,keepdims=True)+x.mean()


class CellReliabilityTests(unittest.TestCase):
    def test_common_effect_matches_normalized_reference_centering_and_count_guards(self):
        x=np.arange(1,73).reshape(6,3,4);p=(x+.5)/(x+.5).sum(axis=0,keepdims=True)
        residual=np.log(p);residual-=residual.mean(axis=2,keepdims=True);residual-=residual.mean(axis=0,keepdims=True)
        np.testing.assert_allclose(common_effect(x,pseudocount=.5),residual.mean(axis=1),atol=1e-14)
        for bad in [x+.1,np.zeros_like(x),x[:,:,:1],-x]:
            with self.assertRaises(ValueError):common_effect(bad,pseudocount=.5)

    def test_thin_QR_matches_dense_cross_positive_part_and_exact_spectrum_controls(self):
        rng=np.random.default_rng(3);a=centered(rng.normal(size=(17,5)));b=a+.5*centered(rng.normal(size=(17,5)))
        old=np.linalg.qr(centered(rng.normal(size=(17,4))))[0]
        choices,audit=cross_half_bases(a,b,old,sign_seed=9)
        matrix=(a@b.T+b@a.T)/8;values,vectors=np.linalg.eigh(matrix);selected=values>1e-10
        expected=(vectors[:,selected]*values[selected][None,:])@vectors[:,selected].T
        np.testing.assert_allclose(choices['cross']@choices['cross'].T,expected,atol=1e-13)
        self.assertLessEqual(audit['rank'],4);self.assertLessEqual(audit['cross_half_spectrum']['thin_dimension'],10)
        for value in choices.values():np.testing.assert_allclose(value.T@value,choices['cross'].T@choices['cross'],atol=1e-13)
        np.testing.assert_array_equal(np.sum(choices['cross']**2,axis=1),np.sum(choices['own_sign']**2,axis=1))
        with self.assertRaises(ValueError):cross_half_bases(a+1,b,old,sign_seed=9)
        with self.assertRaises(ValueError):cross_half_bases(a,b,old*np.arange(1,5)[None,:]+.1,sign_seed=9)

    def test_replicated_signal_retained_opposite_noise_removed_and_zero_rank_explicit(self):
        rng=np.random.default_rng(8);raw_u=rng.normal(size=(6,2));raw_z=rng.normal(size=(5,2))
        u=np.linalg.qr(raw_u-raw_u.mean(axis=0,keepdims=True))[0];z=np.linalg.qr(raw_z-raw_z.mean(axis=0,keepdims=True))[0].T
        signal=2*u[:,0,None]*z[0,None,:];noise=.8*u[:,1,None]*z[1,None,:]
        choices,audit=cross_half_bases(signal+noise,signal-noise,u,sign_seed=3)
        self.assertEqual(audit['rank'],1);self.assertEqual(audit['cross_half_spectrum']['negative_eigenvalue_count'],1)
        np.testing.assert_allclose(choices['cross']@choices['cross'].T,np.outer(u[:,0],u[:,0]),atol=1e-13)
        self.assertAlmostEqual(audit['cross_half_spectrum']['negative_eigenvalue_mass'],.16,places=12)
        zero,z_audit=cross_half_bases(signal,-signal,u,sign_seed=3)
        self.assertFalse(z_audit['eligible']);self.assertEqual(zero['cross'].shape,(6,0))
        self.assertTrue(z_audit['positive_eigenvalues_are_not_significance_certificates'])

    def test_three_donor_cyclic_mismatch_cannot_supply_forced_positive_rank(self):
        rng=np.random.default_rng(12);a=centered(rng.normal(size=(8,3)));old=np.linalg.qr(a)[0][:,:2]
        _,audit=cross_half_bases(a,a,old,sign_seed=3)
        mismatch=(a@np.roll(a,1,axis=1).T+np.roll(a,1,axis=1)@a.T)/4
        np.testing.assert_allclose(mismatch,-.5*(a@a.T/2),atol=1e-13)
        self.assertEqual(audit['cyclic_donor_mismatch_spectrum_diagnostic_only']['positive_rank'],0)
        self.assertEqual(audit['rank'],2)

    def cases(self):
        plan=json.loads((ROOT/'configs/deconvolution-cell-reliability-v1.json').read_text())
        plan.update(expected_pools=6,expected_fit_calls=132,expected_prediction_rows=132,expected_source_fits=24)
        plan['datasets']={name:{'expected_pools':3,'expected_donors':3,'minimum_converged_pools':3,'required_improved_donors':2} for name in ['kang','baron']}
        plan['fit_settings']['max_iterations']=200
        cases=[]
        for dataset in plan['datasets']:
            cells={}
            for d in range(3):
                cells['d'+str(d)]=[sparse.csr_matrix(np.tile(np.array([20+10*d,45-10*d,15+4*k,10+2*d,30-4*k]),(6,1))) for k in range(2)]
            for query in cells:
                donors=[d for d in cells if d!=query];groups=[cells[d] for d in donors]
                counts=np.stack([np.stack([np.asarray(m.sum(axis=0)).ravel() for m in g],axis=1) for g in groups]);raw=np.transpose(counts,(1,2,0))+.5;reference=raw/raw.sum(axis=0,keepdims=True)
                joint=np.full(4,.25);observed=np.round(10000*(reference.reshape(5,4)@joint))
                parent=fit_strict_free(TemplateGeneContext(observed,reference,np.empty((5,0))))
                cases.append({'dataset':dataset,'case_id':query+'|state','donor':query,'condition':'state','types':['a','b'],'genes':np.arange(5),
                    'training_audit':{'training_donors':donors},'training_counts':counts,'training_counts_replay_original_reference':True,
                    'source_cells':groups,'source_cell_audits':[{'source_donor':d} for d in donors],'reference':reference,'observed':observed,'truth':np.array([.5,.5]),'parent_free_fit':parent})
        return cases,plan

    def test_full_pipeline_four_variants_all_costs_seed_replay_and_failures_retained(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/'good';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):result=run_cell_reliability(cases,plan,output)
            self.assertEqual((result['actual_fits'],result['source_covariance_calls'],result['source_covariance_eligible'],result['new_paid_free_seeds']),(132,24,24,6))
            self.assertEqual(result['fit_exceptions'],0);self.assertEqual(result['source_fit_exceptions'],0);self.assertTrue(result['all_parent_free_replays'])
            self.assertEqual(len(result['development_gates']),8);self.assertGreater(result['source_attempt_seconds_included_in_preparation'],0)
            with np.load(output/'source-bases-and-halves.npz') as arrays:self.assertEqual(len(arrays.files),24*6)
            failed=root/'source-failure';failed.mkdir()
            with patch('emfm.evaluation.cell_reliability.study.cross_half_bases',side_effect=RuntimeError('controlled')),contextlib.redirect_stdout(io.StringIO()):result=run_cell_reliability(cases,plan,failed)
            self.assertEqual((result['actual_fits'],result['source_fit_exceptions'],result['fit_exceptions']),(132,24,120));self.assertFalse(result['all_development_gates_pass'])
            unavailable=root/'ineligible';unavailable.mkdir()
            with patch('emfm.evaluation.cell_reliability.study.cross_half_bases',return_value=({'cross':np.empty((5,0))},{'eligible':False,'status':'no_positive_direction'})),contextlib.redirect_stdout(io.StringIO()):result=run_cell_reliability(cases,plan,unavailable)
            self.assertEqual((result['source_fit_exceptions'],result['source_covariance_eligible'],result['fit_exceptions']),(0,0,120));self.assertFalse(result['all_development_gates_pass'])
            seed_failed=root/'seed-failure';seed_failed.mkdir()
            with patch('emfm.evaluation.cell_reliability.study.fit_strict_free',side_effect=RuntimeError('controlled')),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'strict seeds unavailable'):run_cell_reliability(cases,plan,seed_failed)
            self.assertEqual(json.loads((seed_failed/'summary.json').read_text())['fit_exceptions'],132)
            with self.assertRaises(FileExistsError):run_cell_reliability(cases,plan,output)

    def test_source_split_count_axes_and_query_exclusion_guards(self):
        cases,plan=self.cases();cases[0]['training_counts']=cases[0]['training_counts']+1
        with tempfile.TemporaryDirectory() as temporary,contextlib.redirect_stdout(io.StringIO()):result=run_cell_reliability(cases,plan,temporary)
        self.assertEqual(result['source_fit_exceptions'],4);self.assertEqual(result['fit_exceptions'],20);self.assertFalse(result['all_development_gates_pass'])
        cases,plan=self.cases();cases[0]['training_audit']['training_donors'][0]=cases[0]['donor']
        with tempfile.TemporaryDirectory() as temporary,contextlib.redirect_stdout(io.StringIO()):result=run_cell_reliability(cases,plan,temporary)
        self.assertEqual(result['source_fit_exceptions'],4);self.assertEqual(result['fit_exceptions'],20)

    def test_unique_cases_nonSlurm_and_exact_source_guards(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError,'unique original'):run_cell_reliability(cases[:-1]+[cases[0]],plan,temporary)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/cell_reliability/run.py')]
        for prefix in ['raw','baseline','kang','baron','pancreas','decomposition','capacity','count','precision']:command+=['--'+prefix+'-input','absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',env=env);self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)
        env.update(SLURM_JOB_ID='fixture',EMFM_JOB_SOURCE_COMMIT='b'*40)
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',env=env);self.assertEqual(result.returncode,1);self.assertIn('Exact submitted source',result.stderr)


if __name__=='__main__':unittest.main()
