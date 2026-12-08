import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from emfm.evaluation.capacity_evidence.study import adjusted_rand,complete_mean,fit_reason,analyze_point,run,plot


def tiny(root,*,failed=False,unavailable=False):
    fit={'converged':True,'mean_gene_posterior_entropy':.2,'labels':[0,0,1,1]}
    audit={'geometry':'geometry0','programs':{'count':{**fit,'program_sizes':[2,2]}}}
    (root/'program-audits.json').write_text(json.dumps([audit]))
    names=['shared_count_M2','shared_count_random_M2']
    summary={'metrics':[{'method':name,'folds':8,'certified_folds':7 if failed else 8,
                         'RMSE_all_folds':None if failed else .1+i*.01} for i,name in enumerate(names)],
             'preparation_seconds':3.,'independent_validation_seconds':1.}
    (root/'summary.json').write_text(json.dumps(summary))
    scores={key:{'eligible':True,'hard_partition_NLL_per_RNA':value}
            for key,value in [('count',1.),('count_random',1.2),('one_group',1.3)]}
    directions=[{'direction':d,'training_count_fit':fit,'scores':scores} for d in ['A->B','B->A']]
    with gzip.open(root/'source-validation.jsonl.gz','wt') as f:
        f.write(json.dumps({'geometry':'geometry0','validation':{'directions':[] if unavailable else directions}})+'\n')
    with gzip.open(root/'fit-traces.jsonl.gz','wt') as f:
        for name in names:
            f.write(json.dumps({'method':name,'sample_id':'tiny','geometry':'geometry0','attempt_wall_seconds':.5,
                               'fit':{'converged':not failed,'trials':[{'stationarity_passed':not failed,'iterations':2}]}})+'\n')
    controller={'metrics':[{'dataset':'cellbench','RMSE':None if failed else .1,'qualified_units':7 if failed else 8}]}
    return controller


class CapacityEvidenceTests(unittest.TestCase):
    def test_ari_label_permutation_and_trivial_partition_and_axis_guard(self):
        self.assertEqual(adjusted_rand([0,0,1,1],[9,9,7,7]),1.)
        self.assertEqual(adjusted_rand([0,0,0],[1,1,1]),1.)
        self.assertAlmostEqual(adjusted_rand([0,0,1,1],[0,1,0,1]),-.5)
        for a,b in [([0],[1]),([0,1],[1]),([[0,1]],[[1,0]])]:
            with self.assertRaises(ValueError):adjusted_rand(a,b)

    def test_no_qualified_only_mean(self):
        self.assertIsNone(complete_mean([]));self.assertIsNone(complete_mean([1,None]))
        self.assertIsNone(complete_mean([1,float('nan')]))
        self.assertEqual(complete_mean([1,3]),2.)

    def test_failures_classified_at_distinct_gates(self):
        self.assertEqual(fit_reason({'status':'source_partition_ineligible'}),'source_partition_ineligible')
        self.assertEqual(fit_reason({'error':'tiny'}),'fit_exception')
        self.assertEqual(fit_reason({'trials':[{'stationarity_passed':False}]}),'failed_stationarity')
        self.assertEqual(fit_reason({'trials':[{'stationarity_passed':True}],
                                    'locally_type_identified':False}),'failed_local_RNA_type_identification')

    def test_tiny_readonly_evidence_replays_controller_and_preserves_failures(self):
        for failed in [False,True]:
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);controller=tiny(root,failed=failed)
                before={p.name:p.read_bytes() for p in root.iterdir()}
                result=analyze_point(root,controller,'cellbench',2)
                self.assertEqual(before,{p.name:p.read_bytes() for p in root.iterdir()})
                learned=result['curves'][0]
                self.assertEqual(learned['units'],8);self.assertEqual(learned['qualified_units'],7 if failed else 8)
                self.assertEqual(learned['RMSE'],None if failed else .1)
                self.assertEqual(learned['mean_ARI_all_half_pairs'],1.)
                self.assertAlmostEqual(learned['count_minus_random_NLL_all_directions'],-.2)
                self.assertEqual(learned['bulk_optimizer_iterations'],2)
                self.assertTrue(learned['native_preparation_includes_validation'])
                controller['metrics'][0]['RMSE']=.9
                with self.assertRaisesRegex(ValueError,'replay'):analyze_point(root,controller,'cellbench',2)

    def test_unavailable_source_halves_keep_full_denominators(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);controller=tiny(root,unavailable=True)
            r=analyze_point(root,controller,'cellbench',2)['curves'][0]
            self.assertEqual(r['source_half_pairs'],1);self.assertEqual(r['qualified_half_pairs'],0)
            self.assertEqual(r['expected_source_validation_directions'],2)
            self.assertEqual(r['source_geometries_without_directions'],1)
            self.assertIsNone(r['mean_ARI_all_half_pairs']);self.assertIsNone(r['count_minus_one_NLL_all_directions'])
            with self.assertRaisesRegex(ValueError,'Complete fixed grid'):run([],root)

    def test_production_plan_exact_full_adopted_grid_and_slurm_guard(self):
        p=json.loads(Path('configs/deconvolution-capacity-evidence-v1.json').read_text())
        self.assertEqual(len(p['parents']),15)
        self.assertEqual({(v['dataset'],v['M']) for v in p['parents'].values()},
                         {(d,m) for d in ['kang-baron','cellbench','gse220605'] for m in [1,2,4,8,16]})
        env={k:v for k,v in os.environ.items() if k not in ('SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT')}
        r=subprocess.run([sys.executable,'scripts/capacity_evidence/run.py','--layout','missing',
            '--layout-sha256','missing','--storage-root','missing','--run-id','missing',
            '--expected-source','missing'],capture_output=True,text=True,env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('require Slurm',r.stderr)
        self.assertNotIn('FileNotFoundError',r.stderr)

    def test_artificial_plot_exports_missing_scores_without_mutating_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);controller=tiny(root)
            row=analyze_point(root,controller,'cellbench',2)['curves'][0]
            rows=[]
            for dataset in ['kang','baron','cellbench','gse220605']:
                for m in [1,2,4,8,16]:
                    for kind in ['learned','random']:
                        rows.append({**row,'dataset':dataset,'M':m,'method':kind,'RMSE':None if m==8 else .1})
            p=root/'curves.json';p.write_text(json.dumps(rows));before=p.read_bytes()
            self.assertEqual(len(plot(root)),8);self.assertEqual(before,p.read_bytes())
            self.assertTrue(all(q.stat().st_size>100 for q in root.glob('capacity_evidence_*')))


if __name__=='__main__':unittest.main()
