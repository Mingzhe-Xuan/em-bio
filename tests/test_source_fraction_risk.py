import contextlib
import inspect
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
from emfm.models.source_fraction_risk import inner_donor_cases,select_source_risk
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.evaluation.source_fraction_risk import run_source_fraction_risk
from emfm.evaluation.source_fraction_risk.study import _inner_fits


def tiny_counts():
    rng=np.random.default_rng(37);base=rng.integers(30,90,size=(20,2))
    return np.stack([base*np.array([2,7]),base*np.array([5,3]),base*np.array([7,2])])*100


def score_records():
    return [{'inner_query_donor':d,'candidate':m,'MSE':v,'converged':True,'panel_UMIs':n}
        for d,vv,n in [('a',[.01,.1],100000),('b',[.2,.1],1)] for m,v in zip(['raw','context'],vv)]


class SourceFractionRiskTests(unittest.TestCase):
    def test_source_count_exclusion_and_exact_RNA_target(self):
        counts=tiny_counts();donors=['a','b','c'];inner=inner_donor_cases(counts,donors,excluded_query_donor='query',pseudocount=.5)
        self.assertEqual(len(inner),3)
        for i,c in enumerate(inner):
            self.assertNotIn(donors[i],c['inner_reference_donors']);self.assertNotIn('query',c['inner_reference_donors'])
            np.testing.assert_array_equal(c['observed'],counts[i].sum(axis=1))
            np.testing.assert_allclose(c['known_source_RNA_truth'],counts[i].sum(axis=0)/counts[i].sum())
            expected=counts[np.arange(3)!=i]+.5;expected=np.transpose(expected/expected.sum(axis=1,keepdims=True),(1,2,0))
            np.testing.assert_array_equal(c['reference'],expected)
            self.assertGreater(abs(c['known_source_RNA_truth'][0]-.5),.1)
        for names,excluded,c in [(donors,'a',counts),(['a','a','b'],'query',counts),(['a','b'],'query',counts[:2]),(donors,'query',counts+.2)]:
            with self.assertRaises(ValueError):inner_donor_cases(c,names,excluded_query_donor=excluded,pseudocount=.5)

    def test_inner_raw_fit_recovers_known_origins_on_matched_profiles(self):
        counts=tiny_counts();c=inner_donor_cases(counts,['a','b','c'],excluded_query_donor='q',pseudocount=.5)[0]
        fit=fit_strict_free(TemplateGeneContext(c['observed'],c['reference'],np.empty((20,0))))
        self.assertTrue(fit['converged']);np.testing.assert_allclose(fit['weights'],c['known_source_RNA_truth'],atol=3e-5)

    def test_fraction_risk_is_equal_donor_not_read_weighted_or_likelihood(self):
        records=score_records()
        for r in records:r['negative_log_score_per_read']=0 if r['candidate']=='raw' else 100
        selected=select_source_risk(records,['raw','context'],['a','b']);self.assertEqual(selected['selected'],'context')
        self.assertAlmostEqual(selected['risks']['raw'],.105);self.assertFalse(selected['outer_query_expression_used'])
        for r in records:r['MSE']=.1
        self.assertEqual(select_source_risk(records,['raw','context'],['a','b'])['selected'],'raw')
        self.assertNotIn('outer_truth',inspect.signature(select_source_risk).parameters)
        with self.assertRaises(TypeError):select_source_risk(records,['raw','context'],['a','b'],outer_truth=np.array([.2,.8]))

    def test_incomplete_duplicate_and_failed_fits_cannot_be_dropped(self):
        records=score_records()
        for bad in [records[:-1],records+[records[0]],records+[{'inner_query_donor':'other','candidate':'raw','MSE':0,'converged':True}]]:
            with self.assertRaises(ValueError):select_source_risk(bad,['raw','context'],['a','b'])
        for invalid in [None,-1,float('inf')]:
            changed=[dict(r) for r in records];changed[0]['MSE']=invalid
            result=select_source_risk(changed,['raw','context'],['a','b']);self.assertFalse(result['converged']);self.assertIsNone(result['selected'])
        records[0]['converged']=False
        self.assertFalse(select_source_risk(records,['raw','context'],['a','b'])['converged'])

    def test_partition_failure_retains_all_candidate_attempts(self):
        inner=inner_donor_cases(tiny_counts(),['a','b','c'],excluded_query_donor='q',pseudocount=.5)[0]
        plan=json.loads(Path('configs/deconvolution-source-fraction-risk-v1.json').read_text())
        with patch('emfm.evaluation.source_fraction_risk.study.source_partition',side_effect=ValueError('not supported')):
            events,audit=_inner_fits(inner,plan,7)
        self.assertEqual({e['candidate'] for e in events},set(plan['candidates']));self.assertEqual(len(events),3)
        failed=next(e for e in events if e['candidate']=='program_4');self.assertFalse(failed['fit']['converged']);self.assertIn('not supported',audit['source_partition_error'])

    def test_integrated_parent_reuse_truth_independence_cost_and_failure(self):
        counts=tiny_counts();ref=np.transpose((counts+.5)/(counts+.5).sum(axis=1,keepdims=True),(1,2,0));y=counts[0].sum(axis=1)
        raw=fit_strict_free(TemplateGeneContext(y,ref,np.empty((20,0))))
        candidates=['raw_free','old_log_context','program_4'];parents={}
        for method,pred in zip(candidates,[raw['weights'],[.3,.7],[.6,.4]]):
            parents['tiny','q',method]={'fit':{**raw,'weights':pred},'attempt_wall_seconds':2.}
        plan={'expected_pools':1,'expected_inner_fits':9,'expected_inner_cases':3,'expected_prediction_rows':4,'reference_pseudocount':{'tiny':.5},'selection_tolerance':1e-12,
            'candidates':candidates,'methods':candidates+['source_risk_select'],'controls':candidates,'primary_method':'source_risk_select',
            'parent_fraction_replay_tolerance':1e-5,'seed':17,'datasets':{'tiny':{'expected_pools':1,'expected_donors':1,'minimum_converged_pools':1,'required_improved_donors':1}}}
        case={'dataset':'tiny','case_id':'q','donor':'outer','condition':'same','types':['x','y'],'observed':y,'reference':ref,'genes':np.arange(20),
            'training_counts':counts,'training_audit':{'training_donors':['a','b','c']},'parent_free_fit':raw,'truth':np.array([.1,.9])}
        def mock_fit(inner,plan,seed):
            target=inner['known_source_RNA_truth']
            return [{'candidate':m,'fit':{'weights':target if m=='old_log_context' else np.array([.5,.5]),'converged':True,'status':'pass'},'attempt_wall_seconds':1.} for m in candidates],{'source_partition_seconds':.1}
        selections=[]
        for truth in [np.array([.1,.9]),np.array([.9,.1])]:
            with tempfile.TemporaryDirectory() as folder,patch('emfm.evaluation.source_fraction_risk.study._inner_fits',side_effect=mock_fit),contextlib.redirect_stdout(io.StringIO()):
                summary=run_source_fraction_risk([{**case,'truth':truth}],plan,folder,parent_profile_fits=parents)
                selections.append(json.loads((Path(folder)/'source-selections.json').read_text())[0]['selected'])
                self.assertEqual(summary['actual_inner_fits'],9);self.assertEqual(summary['inherited_outer_fit_seconds'],6.)
                rows=[json.loads(s) for s in (Path(folder)/'predictions.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows),4);self.assertEqual(rows[-1]['prediction'],[.3,.7]);self.assertGreaterEqual(rows[-1]['attempt_wall_seconds'],6.)
                self.assertEqual(summary['inner_cases'],3);self.assertTrue(summary['all_original_parent_free_replays'])
        self.assertEqual(selections,['old_log_context','old_log_context'])
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError,'frozen outer fits'):run_source_fraction_risk([case],plan,folder,parent_profile_fits={})

    def test_cli_rejects_non_slurm_before_processing(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        args=[sys.executable,'scripts/source_fraction_risk/run.py']
        for p in ['raw','baseline','kang','baron','pancreas','profile']:args+=['--'+p+'-input','not-a-real-path','--'+p+'-status','not-a-real-path']
        result=subprocess.run(args+['--storage-root','not-a-real-path','--run-id','tiny','--expected-source','x'],env=env,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
