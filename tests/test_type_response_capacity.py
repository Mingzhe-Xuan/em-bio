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
from scipy import sparse
from scipy.special import softmax
import test_template_context_validation as strict_tests
import test_baron_context_validation as baron_tests
from emfm.data.baron_pancreas.benchmark import training_reference
from emfm.data.program_benchmark import observed_pool
from emfm.models.type_response_capacity import response_bases,clr_profile,fit_projection,split_cells
from emfm.evaluation.type_response_capacity import run_type_response_capacity
from emfm.evaluation.type_response_capacity.inputs import prepare_oracle_cases

ROOT=Path(__file__).resolve().parents[1]


class TypeResponseCapacityTests(unittest.TestCase):
    def reference(self):
        rng=np.random.default_rng(13)
        mean=rng.normal(0,.5,(9,3));loadings=rng.normal(0,.4,(9,3,3));latent=rng.normal(size=(3,4));latent-=latent.mean(axis=1,keepdims=True)
        return softmax(mean[:,:,None]+np.einsum('gkr,rd->gkd',loadings,latent),axis=0)

    def test_equal_rank_orthogonality_and_exact_within_type_covariance_control(self):
        reference=self.reference();mean,bases,audit=response_bases(reference);rank=audit['equal_rank']
        self.assertGreater(rank,0);self.assertLessEqual(rank,3);self.assertTrue(audit['mismatch_is_not_a_single_global_donor_permutation'])
        self.assertEqual({b.shape for b in bases.values()},{(27,rank)})
        for basis in bases.values():np.testing.assert_allclose(basis.T@basis,np.eye(rank),atol=1e-13)
        clr=np.log(reference);clr-=clr.mean(axis=0,keepdims=True);residual=clr-mean[:,:,None]
        perm=audit['type_training_donor_permutations'];wrong=np.stack([residual[:,k,perm[k]] for k in range(3)],axis=1)
        for k in range(3):np.testing.assert_allclose(wrong[:,k]@wrong[:,k].T,residual[:,k]@residual[:,k].T,atol=1e-13)
        self.assertGreater(np.linalg.norm(wrong[:,0]@wrong[:,1].T-residual[:,0]@residual[:,1].T),.1)
        self.assertFalse(audit['target_expression_used_to_learn_directions'])
        for bad in [reference*2,np.zeros_like(reference),reference[:,:,:1]]:
            with self.assertRaises(ValueError):response_bases(bad)

    def test_common_only_spaces_agree_and_opposite_type_responses_do_not_fake_rank(self):
        direction=np.array([1.,-.5,.2,-.7]);z=np.array([-1.,0.,1.]);mean=np.array([[.2,.1],[.1,.3],[.5,.2],[.2,.4]])
        reference=softmax(np.log(mean)[:,:,None]+direction[:,None,None]*z[None,None,:],axis=0)
        baseline,bases,audit=response_bases(reference);self.assertEqual(audit['equal_rank'],1)
        a,b=[bases[key] for key in ['common_response','type_specific_response']]
        np.testing.assert_allclose(a@a.T,b@b.T,atol=1e-13)
        opposite=softmax(np.log(mean)[:,:,None]+direction[:,None,None]*np.array([1.,-1.])[None,:,None]*z[None,None,:],axis=0)
        _,bases,audit=response_bases(opposite)
        self.assertEqual(audit['spectra']['type_specific_response']['algebraic_rank'],1)
        self.assertEqual(audit['spectra']['common_response']['algebraic_rank'],0)
        self.assertFalse(audit['eligible_equal_rank_comparison']);self.assertEqual(audit['equal_rank'],0)
        self.assertTrue(all(basis.shape==(8,0) for basis in bases.values()))

    def test_projection_is_least_squares_and_validation_half_is_not_a_fit_input(self):
        mean,bases,_=response_bases(self.reference());basis=bases['type_specific_response'];fit=mean+np.arange(27).reshape(9,3)*.01
        prediction,beta=fit_projection(mean,basis,fit)
        expected=np.linalg.lstsq(basis,(fit-mean).reshape(-1),rcond=None)[0]
        np.testing.assert_allclose(beta,expected,atol=1e-13)
        self.assertLessEqual(np.mean((prediction-fit)**2),np.mean((mean-fit)**2)+1e-13)
        validation=fit+.3;first=float(np.mean((prediction-validation)**2));validation[0,0]+=20
        repeat,repeat_beta=fit_projection(mean,basis,fit)
        np.testing.assert_array_equal(prediction,repeat);np.testing.assert_array_equal(beta,repeat_beta)
        self.assertNotAlmostEqual(first,float(np.mean((repeat-validation)**2)))
        with self.assertRaises(TypeError):fit_projection(mean,basis,fit,validation=validation)
        with self.assertRaises(ValueError):fit_projection(mean,basis*2,fit)
        np.testing.assert_allclose(clr_profile(np.array([[1,0],[2,3],[0,4]]),.5).mean(axis=0),0.,atol=1e-14)
        with self.assertRaises(ValueError):clr_profile([[1,-1]],.5)

    def test_cell_split_is_deterministic_disjoint_full_coverage_and_value_independent(self):
        cells=[sparse.csr_matrix(np.arange(n*4).reshape(n,4)+1) for n in [5,7]]
        halves,audit=split_cells(cells,case_id='donor|state',seed=42)
        repeat,second=split_cells(cells,case_id='donor|state',seed=42)
        self.assertEqual(audit,second)
        for name in halves:np.testing.assert_array_equal(halves[name],repeat[name])
        np.testing.assert_array_equal(halves['A']+halves['B'],np.stack([np.asarray(x.sum(axis=0)).ravel() for x in cells],axis=1))
        self.assertTrue(all(r['disjoint_full_cell_coverage'] and abs(r['half_cells']['A']-r['half_cells']['B'])<=1 for r in audit))
        _,changed=split_cells([x*100 for x in cells],case_id='donor|state',seed=42)
        self.assertEqual(audit,changed)
        with self.assertRaises(ValueError):split_cells([sparse.csr_matrix([[1,2]])],case_id='x',seed=42)

    def cases(self):
        plan=json.loads((ROOT/'configs/deconvolution-type-response-capacity-v1.json').read_text())
        plan.update(expected_pools=4,expected_rows=64,expected_basis_audits=8,split_seeds=[7])
        plan['datasets']={name:{'expected_pools':2,'expected_donors':2,'required_improved_donors':1} for name in ['kang','baron']}
        rng=np.random.default_rng(4);reference=self.reference();cases=[]
        training=np.transpose(np.round(10000*reference),(2,0,1))
        for dataset in plan['datasets']:
            for i in range(2):
                target=[sparse.csr_matrix(rng.poisson(30*reference[:,k,i],size=(24,9))) for k in range(3)]
                cases.append({'dataset':dataset,'case_id':dataset+str(i)+'|state','donor':dataset+str(i),'condition':'state','types':['a','b','c'],
                    'genes':np.arange(9),'training_counts':training,'target_cells':target,'training_audit':{'training_donors':['t0','t1','t2','t3']},
                    'original_reference_replayed':True,'target_whole_pool_UMIs':int(sum(x.sum() for x in target))})
        return cases,plan

    def test_complete64_oracle_records_and_controlled_failures_retained_with_all_gates_false(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/'new';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):summary=run_type_response_capacity(cases,plan,output)
            self.assertEqual((summary['oracle_rows'],summary['source_basis_audits'],summary['oracle_exceptions']),(64,8,0))
            self.assertEqual(len(summary['metrics']),16);self.assertEqual(len(summary['capacity_gates']),4)
            self.assertTrue(summary['oracle_only']);self.assertFalse(summary['deconvolution_accuracy_claim']);self.assertFalse(summary['independent_validation_claim'])
            rows=[json.loads(line) for line in (output/'oracle-scores.jsonl').read_text().splitlines()]
            self.assertTrue(all(r['oracle'] and r['target_pure_type_expression_used_for_oracle'] and not r['deployed_deconvolution_prediction'] for r in rows))
            self.assertEqual({r['direction'] for r in rows},{'A->B','B->A'})
            failed=root/'failed';failed.mkdir()
            with patch('emfm.evaluation.type_response_capacity.study.response_bases',side_effect=RuntimeError('controlled source failure')),contextlib.redirect_stdout(io.StringIO()):
                result=run_type_response_capacity(cases,plan,failed)
            self.assertEqual((result['oracle_rows'],result['oracle_exceptions']),(64,64));self.assertFalse(result['all_capacity_gates_pass'])
            self.assertTrue(all(r['valid_records']==0 for r in result['metrics']))
            with self.assertRaises(FileExistsError):run_type_response_capacity(cases,plan,output)
            missing=copy.deepcopy(cases);missing[0]['original_reference_replayed']=False;output=root/'replay';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'reference replay missing'):run_type_response_capacity(missing,plan,output)

    def original_inputs(self,root):
        counts,meta,baseline,_,frozen=strict_tests.StrictTemplateValidationTests().fixture(root)
        kang={r['case_id']:{'case':r,'audit':frozen['template_audits'][r['case_id']],
            'free':next(f for f in frozen['free_fits'] if f['case_id']==r['case_id'])} for r in frozen['template_cases']}
        bc,bm,bp,_=baron_tests.BaronContextValidationTests().fixture();baron={}
        for donor in bp['donors']:
            ref,genes,audit=training_reference(bc,bm['donor'],bm['cell_type'],held_out=donor,types=bp['types'],**bp['gene_selection'],pseudocount=bp['reference_pseudocount'])
            observed,truth=observed_pool(bc,[np.flatnonzero((bm['donor'].to_numpy()==donor)&(bm['cell_type'].to_numpy()==label)) for label in bp['types']],genes)
            key=donor+'|unpaired_baseline';baron[key]={'audit':{**audit,'reference':ref},'case':{'types':bp['types'],'observed_UMIs':int(observed.sum()),'UMI_source_truth':truth['UMI_source_proportions']},'free':{}}
        return counts,meta,baseline,frozen['cohort'],kang,bc,bm,bp,baron

    def test_original_input_recipes_replay_training_exclusion_and_changed_axis_or_truth_reject(self):
        with tempfile.TemporaryDirectory() as temporary:
            args=self.original_inputs(Path(temporary));cases=prepare_oracle_cases(*args)
            self.assertEqual(len(cases),10)
            for case in cases:
                self.assertNotIn(case['donor'],case['training_audit']['training_donors'])
                self.assertTrue(case['original_reference_replayed']);self.assertEqual(case['training_counts'].shape[1:],(len(case['genes']),3))
                self.assertEqual(case['target_whole_pool_UMIs'],int(sum(x.sum() for x in case['target_cells'])))
            changed=list(args);changed[4]=copy.deepcopy(args[4]);changed[4]['a|ctrl']['case']['UMI_source_truth']=[.9,.05,.05]
            with self.assertRaisesRegex(ValueError,'Original observed'):prepare_oracle_cases(*changed)
            changed=list(args);changed[8]=copy.deepcopy(args[8]);changed[8]['human1|unpaired_baseline']['audit']['selected_gene_positions']=[999]
            with self.assertRaisesRegex(ValueError,'pancreas reference/panel'):prepare_oracle_cases(*changed)

    def test_unique_units_nonSlurm_and_source_mismatch_guards(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError,'unique original cases'):run_type_response_capacity(cases[:-1]+[cases[0]],plan,temporary)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/type_response_capacity/run.py')]
        for prefix in ['raw','baseline','kang','baron','pancreas','decomposition']:command+=['--'+prefix+'-input','absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',env=env);self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)
        env.update(SLURM_JOB_ID='fixture',EMFM_JOB_SOURCE_COMMIT='b'*40)
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',env=env);self.assertEqual(result.returncode,1);self.assertIn('Exact submitted source',result.stderr)


if __name__=='__main__':unittest.main()
