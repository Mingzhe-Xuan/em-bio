import contextlib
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
from emfm.evaluation.affine_reference_cone.native import source_profiles,run_native_cone
from emfm.evaluation.affine_reference_cone import run_affine_cone
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from emfm.models.affine_reference_cone import AffineReferenceCone,fit_affine_cone
from test_affine_reference_cone import example


def native_tiny():
    _,r=example();source=r.reshape(4,4).T*1000000
    pooled=np.column_stack([(source[:2].sum(axis=0)+.5)/2000002,(source[2:].sum(axis=0)+.5)/2000002])
    mixtures=np.array([[.5,.5],[.5,.5],[.7,.3],[.2,.8]])
    x=np.row_stack([source,np.rint((pooled@mixtures.T).T*20000020)])
    labels=np.row_stack([np.repeat(np.eye(2),2,axis=0),mixtures]);ids=np.array(['r0','r1','r2','r3','c0','c1','q0','q1'])
    task={'fold':'original_tiny','source':'tiny','counts':sparse.csr_matrix(x),'labels':labels,'pure':np.array([0,0,1,1,-1,-1,-1,-1]),
        'groups':np.array(['pure']*4+['balanced']*2+['query0','query1']),'ids':ids,'genes':np.array(['a','b','c','d']),
        'reference':np.arange(4),'calibration':np.array([4,5]),'evaluation':np.array([6,7])}
    groups=np.array(['a','b','a','b','ignore','ignore','ignore','ignore'])
    plan=json.loads(Path('configs/deconvolution-affine-reference-cone-v1.json').read_text())
    plan['native_datasets']['cellbench']={'folds':1,'original_pooled_RMSE':0.}
    metadata={'pseudocount':.5,'floor':1e-8,'target':'synthetic RNA mass','count_settings':{'max_iter':2000,'tolerance':1e-10}}
    return task,groups,plan,metadata


class AffineConeStudyTests(unittest.TestCase):
    def test_original_pooled_reference_exactly_nested_and_reference_only(self):
        task,g,_,meta=native_tiny();r,pool,weights,audit=source_profiles(task,g,meta['pseudocount'])
        np.testing.assert_allclose(np.einsum('gkd,kd->gk',r,weights),pool,atol=1e-15)
        self.assertLess(audit['pooled_reference_replay_max_error'],1e-15)
        self.assertTrue(all(row['pseudocount_per_gene']==.25 for row in audit['source_libraries']))
        changed=g.copy();changed[4:]=['q1','q2','q3','q4'];again=source_profiles(task,changed,.5)
        np.testing.assert_array_equal(r,again[0])
        with self.assertRaises(ValueError):source_profiles({**task,'reference':np.r_[task['reference'],task['evaluation'][0]]},g,.5)

    def test_ragged_technical_reference_groups_preserve_all_real_libraries(self):
        task,g,_,meta=native_tiny();task={**task,'reference':np.array([0,1,2])}
        r,pooled,weights,audit=source_profiles(task,g,.5)
        self.assertEqual(r.shape,(4,2,2));self.assertEqual(audit['exact_duplicate_padding_by_type'],[0,1])
        np.testing.assert_array_equal(r[:,1,0],r[:,1,1]);self.assertEqual(weights[1,1],0.)
        used=[name for row in audit['source_libraries'] for name in row['source_ids']]
        self.assertEqual(sorted(used),['r0','r1','r2']);self.assertEqual(len(used),len(set(used)))
        np.testing.assert_allclose(np.einsum('gkd,kd->gk',r,weights),pooled,atol=1e-15)
        model=AffineReferenceCone(task['counts'][6].toarray().ravel(),r)
        self.assertEqual(model.identification['type_reference_ranks'],[2,1]);self.assertTrue(model.identification['type_identified'])
        source_row=task['counts'][2].toarray().ravel()+.5;np.testing.assert_allclose(pooled[:,1],source_row/source_row.sum(),atol=1e-15)

    def test_complete_native_calibration_and_lossless_compact_certificates(self):
        task,g,plan,meta=native_tiny()
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            summary=run_native_cone([task],'cellbench',meta,plan,folder,reference_groups={'tiny':g})
            self.assertTrue(summary['pooled_baseline_replay_passed']);self.assertEqual(summary['unique_count_cases'],4)
            self.assertTrue(all(m['certified_folds']==1 for m in summary['metrics']))
            with gzip.open(Path(folder)/'fit-traces.jsonl.gz','rt') as f:records=[json.loads(line) for line in f]
            self.assertEqual(len(records),12)
            with np.load(Path(folder)/'reference-geometries.npz') as z:
                design=z['geometry0_design'];slices=z['geometry0_type_slices']
            for row in records:
                if row['method']!='affine_cone':continue
                fit=row['fit'];b=np.array(fit['span_coordinates']);eta=np.row_stack([design[:,a:c]@b[a:c] for a,c in slices])
                self.assertGreaterEqual(eta.min(),0);np.testing.assert_allclose(eta.sum(axis=1),fit['weights'],atol=1e-12)
                cert=fit['final_linear_certificate'];sp=cert['dual_cone_multipliers_sparse'];dual=np.zeros(sp['length']);dual[sp['indices']]=sp['values']
                self.assertTrue(np.all(dual>=0));self.assertNotIn('type_contributions',fit)
            cal=json.loads((Path(folder)/'calibrations.json').read_text());self.assertTrue(all(r['calibration_ids']==['c0','c1'] for r in cal))

    def test_failed_native_cone_keeps_whole_fold_unavailable(self):
        task,g,plan,meta=native_tiny();bad={'converged':False,'status':'injected_unmet_gap'}
        with tempfile.TemporaryDirectory() as folder,patch('emfm.evaluation.affine_reference_cone.native.fit_affine_cone',return_value=bad),contextlib.redirect_stdout(io.StringIO()):
            result=run_native_cone([task],'cellbench',meta,plan,folder,reference_groups={'tiny':g})
            metric=next(r for r in result['metrics'] if r['method']=='affine_cone');self.assertIsNone(metric['RMSE_all_folds']);self.assertEqual(metric['certified_folds'],0)
            self.assertEqual(result['fit_attempts']['affine_cone'],4);self.assertFalse(result['better_than_controls']['pooled_squarem'])

    def test_later_geometry_failure_preserves_completed_fold_and_exact_basis(self):
        task,g,plan,meta=native_tiny();plan['native_datasets']['cellbench']['folds']=2
        later={**task,'fold':'invalid_later','reference':np.array([0,1])}
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError,'Every type'):run_native_cone([task,later],'cellbench',meta,plan,folder,reference_groups={'tiny':g})
            for name in ['reference-geometries.npz','reference-audits.json','calibrations.json','fold-progress.json','fit-traces.jsonl.gz','predictions.jsonl.gz']:
                self.assertTrue((Path(folder)/name).is_file(),name)
            self.assertEqual(len(json.loads((Path(folder)/'fold-progress.json').read_text())),3)
            with np.load(Path(folder)/'reference-geometries.npz') as z:self.assertEqual(z['geometry0_design'].shape[0],4)
            with gzip.open(Path(folder)/'fit-traces.jsonl.gz','rt') as f:self.assertEqual(len(f.readlines()),12)

    def test_biological_study_preserves_controls_and_truth_only_scores(self):
        counts,r=example();raw=fit_strict_free(TemplateGeneContext(counts,r,np.empty((4,0))))
        controls=['raw_free','old_log_context','program_4'];parents={('tiny','case',m):{'fit':raw,'attempt_wall_seconds':2.} for m in controls}
        case={'dataset':'tiny','case_id':'case','donor':'d','condition':'same','types':['a','b'],'observed':counts,'reference':r,'truth':np.array([.5,.5]),'genes':np.arange(4),'parent_free_fit':raw}
        plan=json.loads(Path('configs/deconvolution-affine-reference-cone-v1.json').read_text())
        plan.update(expected_pools=1,expected_new_fits=1,expected_prediction_rows=4,datasets={'tiny':{'expected_pools':1,'expected_donors':1,'minimum_converged_pools':1,'required_improved_donors':1}})
        predictions=[]
        for truth in [np.array([.5,.5]),np.array([.1,.9])]:
            with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
                result=run_affine_cone([{**case,'truth':truth}],plan,folder,parent_profile_fits=parents)
                rows=[json.loads(line) for line in (Path(folder)/'predictions.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows),4);self.assertTrue(result['all_original_free_replays']);self.assertTrue(result['legacy_donor_gates_are_diagnostic_only'])
                self.assertEqual(result['inherited_outer_fit_seconds'],6.);predictions.append(rows[-1]['prediction'])
        np.testing.assert_array_equal(predictions[0],predictions[1])

    def test_both_actual_CLIs_require_Slurm_before_reading(self):
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        for script in ['run.py','run_native.py']:
            args=[sys.executable,'scripts/affine_reference_cone/'+script,'--storage-root','missing','--run-id','tiny','--expected-source','x']
            if script=='run.py':
                for name in ['raw','baseline','kang','baron','pancreas','profile']:args+=['--'+name+'-input','missing','--'+name+'-status','missing']
            else:args+=['--dataset','cellbench']
            result=subprocess.run(args,env=env,capture_output=True,text=True);self.assertNotEqual(result.returncode,0);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
