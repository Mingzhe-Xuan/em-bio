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
from emfm.models.source_precision import closed_form_profiles,heldout_score
from emfm.models.count_context import fit_count_context
from emfm.models.type_response_capacity.projection import split_cells
from emfm.evaluation.source_precision import run_source_precision
from emfm.evaluation.source_precision.inputs import prepare_precision_cases
from emfm.evaluation.source_precision.summary import summarize
import test_type_response_capacity as capacity_tests

ROOT=Path(__file__).resolve().parents[1]


class SourcePrecisionTests(unittest.TestCase):
    def test_raw_validation_proper_score_training_zero_and_support(self):
        y=np.array([2,3,5,0]);x=np.array([0,20,30,1]);p=np.array([.1,.2,.3,.4])
        score=heldout_score(y,p,x);q=y/y.sum();positive=q>0
        self.assertTrue(score['valid']);self.assertAlmostEqual(score['nll_per_read'],-np.sum(q*np.log(p)))
        self.assertAlmostEqual(score['KL_per_read'],np.sum(q[positive]*np.log(q[positive]/p[positive])))
        self.assertEqual(score['unseen_gene_UMI_fraction'],.2);self.assertEqual(score['supported']['genes'],2)
        self.assertAlmostEqual(score['supported']['nll_per_read'],-np.array([3,5])@np.log(np.array([.2,.3])/.5)/8)
        self.assertFalse(heldout_score(np.zeros(4),p,x)['valid']);self.assertFalse(heldout_score(y,None,x)['valid'])
        for bad in [p*2,np.array([0,.2,.3,.5])]:
            with self.assertRaises(ValueError):heldout_score(y,bad,x)
        with self.assertRaises(ValueError):heldout_score(y+.1,p,x)
        with self.assertRaises(ValueError):heldout_score(y,p,x,support_count=0)

    def test_training_only_closed_form_projection_normalization_and_guards(self):
        x=np.arange(1,37).reshape(6,2,3)
        result=closed_form_profiles(x,pseudocount=.5);log=np.log((x+.5)/(x+.5).sum(axis=0,keepdims=True))
        baseline=log.mean(axis=2,keepdims=True);common=(log-baseline).mean(axis=1,keepdims=True)
        np.testing.assert_allclose(result['saturated'],(x+.5)/(x+.5).sum(axis=0,keepdims=True))
        np.testing.assert_allclose(result['log_common'],softmax(baseline+common,axis=0))
        for value in result.values():np.testing.assert_allclose(value.sum(axis=0),1.,atol=1e-14)
        for bad in [x+.1,np.zeros_like(x),x[:,:,:1],-x]:
            with self.assertRaises(ValueError):closed_form_profiles(bad,pseudocount=.5)

    def test_independent_strong_persistent_interactions_predict_opposite_counts(self):
        rng=np.random.default_rng(81);a=rng.normal(0,.2,(5,3,1));b=rng.normal(0,.2,(5,1,3));interaction=rng.normal(0,1.,(5,3,3))
        p=softmax(a+b+interaction,axis=0)
        def draw():return np.stack([np.stack([rng.multinomial(10000,p[:,k,d]) for k in range(3)],axis=1) for d in range(3)],axis=2)
        train,validation=draw(),draw();profiles=closed_form_profiles(train,pseudocount=.5)
        count=fit_count_context(train,pseudocount=.5);self.assertTrue(count['converged']);profiles['count_common']=count['type_donor_probabilities']
        losses={name:np.mean([heldout_score(validation[:,k,d],value[:,k,d],train[:,k,d])['nll_per_read'] for k in range(3) for d in range(3)]) for name,value in profiles.items()}
        self.assertLess(losses['saturated'],losses['count_common']);self.assertLess(losses['saturated'],losses['log_common'])

    def test_source_identity_splits_value_independent_disjoint_full_and_panel_stable(self):
        cells=[sparse.csr_matrix(np.arange(1,49).reshape(8,6)),sparse.csr_matrix(np.arange(49,97).reshape(8,6))]
        halves,a=split_cells(cells,case_id='kang|source|ctrl',seed=2026120601)
        smaller,b=split_cells([m[:,:3] for m in cells],case_id='kang|source|ctrl',seed=2026120601)
        _,c=split_cells([m*2 for m in cells],case_id='kang|source|ctrl',seed=2026120601)
        self.assertEqual(a,b);self.assertEqual(a,c)
        np.testing.assert_array_equal(halves['A']+halves['B'],np.stack([np.asarray(m.sum(axis=0)).ravel() for m in cells],axis=1))
        for half in halves:np.testing.assert_array_equal(halves[half][:3],smaller[half])
        self.assertTrue(all(r['disjoint_full_cell_coverage'] for r in a))

    def cases(self):
        plan=json.loads((ROOT/'configs/deconvolution-source-precision-v1.json').read_text())
        plan.update(expected_pools=6,expected_score_rows=576,expected_source_fits=48,expected_split_records=24)
        plan['datasets']={name:{'expected_pools':3,'expected_donors':3,'required_improved_donors':2,'expected_rows_per_pseudocount':144,'expected_source_fits_per_pseudocount':12} for name in ['kang','baron']}
        rng=np.random.default_rng(7);cases=[]
        for dataset in plan['datasets']:
            cells={d:[sparse.csr_matrix(rng.poisson(10+3*k,size=(6,5))) for k in range(2)] for d in ['d0','d1','d2']}
            for query in cells:
                donors=[d for d in cells if d!=query];groups=[cells[d] for d in donors]
                counts=np.stack([np.stack([np.asarray(m.sum(axis=0)).ravel() for m in g],axis=1) for g in groups])
                cases.append({'dataset':dataset,'case_id':query+'|state','donor':query,'condition':'state','types':['a','b'],'genes':np.arange(5),
                    'training_audit':{'training_donors':donors},'training_counts':counts,'training_counts_replay_original_reference':True,
                    'source_cells':groups,'source_cell_audits':[{'source_donor':d} for d in donors]})
        return cases,plan

    def test_full_pipeline_coverage_history_source_aggregation_and_failure_retention(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/'good';output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):result=run_source_precision(cases,plan,output)
            self.assertEqual((result['actual_score_rows'],result['source_IPF_attempts'],result['source_IPF_converged'],result['split_records']),(576,48,48,24))
            self.assertEqual(result['split_failures'],0);self.assertTrue(result['all_source_reference_replays']);self.assertFalse(result['bulk_compositions_estimated'])
            self.assertGreater(result['source_attempt_seconds'],0)
            with np.load(output/'IPF-objective-histories.npz') as history:self.assertEqual(len(history.files),48)
            with gzip.open(output/'scores.jsonl.gz','rt',encoding='utf-8') as stream:rows=[json.loads(line) for line in stream]
            self.assertEqual(len(rows),576)
            for m in result['metrics']:
                self.assertEqual(m['source_donors'],3);self.assertTrue(all(d['rows']==16 for d in m['donors'].values()))
            split_records=[json.loads(line) for line in (output/'cell-split-audits.jsonl').read_text().splitlines()]
            identities={}
            for r in split_records:
                key=(r['dataset'],r['source_donor'],r['condition'],r['seed'])
                if key in identities:self.assertEqual(identities[key],r['types'])
                identities[key]=r['types']
            bad=root/'IPF-failure';bad.mkdir()
            with patch('emfm.evaluation.source_precision.study.fit_count_context',side_effect=RuntimeError('controlled')),contextlib.redirect_stdout(io.StringIO()):failed=run_source_precision(cases,plan,bad)
            self.assertEqual(failed['source_fit_exceptions'],48);self.assertFalse(failed['all_repeatability_gates_pass'])
            with gzip.open(bad/'scores.jsonl.gz','rt',encoding='utf-8') as stream:failed_rows=[json.loads(line) for line in stream]
            self.assertEqual(sum(r['valid'] for r in failed_rows),384);self.assertEqual(len(failed_rows),576)
            split_bad=root/'split-failure';split_bad.mkdir()
            with patch('emfm.evaluation.source_precision.study.split_cells',side_effect=ValueError('controlled')),contextlib.redirect_stdout(io.StringIO()):failed=run_source_precision(cases,plan,split_bad)
            self.assertEqual((failed['source_IPF_attempts'],failed['split_failures'],failed['actual_score_rows']),(0,24,576));self.assertFalse(failed['all_repeatability_gates_pass'])
            with self.assertRaises(FileExistsError):run_source_precision(cases,plan,output)

    def test_actual_source_donor_equal_weight_even_when_panels_unequal(self):
        rows=[]
        for model in ['saturated','count_common','log_common']:
            for donor,losses in [('d0',[1.,1.]),('d1',[5.])]:
                for loss in losses:rows.append({'dataset':'toy','pseudocount':.5,'method':model,'source_donor':donor,'valid':True,'nll_per_read':loss,'KL_per_read':loss,'unseen_gene_UMI_fraction':0.,'supported':{'valid':False}})
        plan={'datasets':{'toy':{'expected_donors':2,'expected_rows_per_pseudocount':9,'expected_source_fits_per_pseudocount':1,'required_improved_donors':1}},'source_pseudocounts':[.5],'methods':['saturated','count_common','log_common'],'controls':['count_common','log_common']}
        result=summarize(rows,[{'dataset':'toy','pseudocount':.5,'converged':True}],plan)
        self.assertEqual(result['metrics'][0]['mean_source_donor_nll_per_read'],3.);self.assertFalse(result['all_repeatability_gates_pass'])

    def test_original_source_cell_count_reference_replay_and_query_exclusion(self):
        with tempfile.TemporaryDirectory() as temporary:
            args=capacity_tests.TypeResponseCapacityTests().original_inputs(Path(temporary));cases=prepare_precision_cases(*args)
            self.assertEqual(len(cases),10)
            for case in cases:
                self.assertNotIn(case['donor'],case['training_audit']['training_donors'])
                for d,groups in enumerate(case['source_cells']):
                    for k,group in enumerate(groups):np.testing.assert_array_equal(np.asarray(group.sum(axis=0)).ravel(),case['training_counts'][d,:,k])
            bad=list(args);bad[4]=copy.deepcopy(args[4]);bad[4]['a|ctrl']['case']['UMI_source_truth']=[.9,.05,.05]
            with self.assertRaisesRegex(ValueError,'Original observed'):prepare_precision_cases(*bad)

    def test_unique_inputs_nonSlurm_and_exact_source_guards(self):
        cases,plan=self.cases()
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError,'unique frozen'):run_source_precision(cases[:-1]+[cases[0]],plan,temporary)
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,str(ROOT/'scripts/source_precision/run.py')]
        for prefix in ['raw','baseline','kang','baron','pancreas','decomposition','capacity','count']:command+=['--'+prefix+'-input','absent','--'+prefix+'-status','absent']
        command+=['--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',env=env);self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)
        env.update(SLURM_JOB_ID='fixture',EMFM_JOB_SOURCE_COMMIT='b'*40)
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',env=env);self.assertEqual(result.returncode,1);self.assertIn('Exact submitted source',result.stderr)


if __name__=='__main__':unittest.main()
