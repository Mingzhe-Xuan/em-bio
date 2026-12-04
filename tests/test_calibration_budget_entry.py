import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from emfm.data.independent_mixture import cell_number_truth,independent_sample_axes
from test_independent_truth import synthetic_table

ROOT=Path(__file__).resolve().parents[1]


def script(name):
    spec=importlib.util.spec_from_file_location('fixture_'+name,ROOT/'scripts'/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class BudgetEntryTests(unittest.TestCase):
    def test_all_six_folds_match_independent_original_anchors_and_cache_full_budget(self):
        count=script('run_independent_counts');readout=script('run_independent_representations');entry=script('run_calibration_budget')
        samples=[c+'_'+str(i) for c in ('Jurkat','Thp1','BT474','MCF7','T47D','hMSC') for i in (1,2,3)]
        samples+=['Mix'+str(m)+'_'+r for m in range(1,7) for r in 'abc']
        axes=independent_sample_axes(samples,cell_number_truth(synthetic_table()));rng=np.random.default_rng(7)
        data={**axes,'sample_ids':np.asarray(samples),'gene_ids':np.asarray(['g'+str(i) for i in range(6)]),
              'values':np.rint(axes['labels']*np.arange(1,7)*10000+2)}
        arrays={'embeddings':np.log1p(data['values'])@rng.normal(size=(6,6)),'cell_ids':np.asarray(samples)}
        vocab={'source_gene_ids':data['gene_ids'],'symbols':data['gene_ids'],'source_gene_to_feature':np.arange(6),'visible_mask':np.ones(6,dtype=bool)}
        rep={'config_sha256':'embedding-fixture','layout':{'cell':4,'dataset':2}}
        parent=json.loads((ROOT/'configs/independent-cellmix-v1.json').read_text());parent.update(ridge_alphas=[.1,10],rbf_bandwidths=[1.])
        plan=json.loads((ROOT/'configs/independent-calibration-budget-v1.json').read_text());plan.update(mixture_label_budgets=[1,15],allocation_seeds=[0,1])
        previous=Path.cwd()
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            try:
                os.chdir(directory);Path('configs').mkdir();Path('logs').mkdir()
                Path(plan['parent_protocol']).write_text(json.dumps(parent));Path('budget.json').write_text(json.dumps(plan))
                with patch('emfm.data.independent_task.load_independent_cache',return_value=(data,axes['folds'],{'config_sha256':'synthetic'})), \
                     patch('emfm.data.independent_embedding.load_independent_representation',return_value=(arrays,vocab,{},rep)), \
                     patch.dict(os.environ,EMFM_JOB_SOURCE_COMMIT='synthetic'),contextlib.redirect_stdout(io.StringIO()):
                    for module,job,argv in [(count,'source-count',['count','--run-id','count-anchor','--squarem-only']),
                            (readout,'source-readout',['readout','--run-id','readout-anchor','--representation-cache','fake-native'])]:
                        with patch.dict(os.environ,SLURM_JOB_ID=job),patch('sys.argv',argv):module.main()
                        Path('logs/job-'+job+'-status.json').write_text(json.dumps({'exit_code':0,'source_commit':'synthetic'}))
                    for unit in ('library','composition'):
                        if unit=='composition':
                            group_plan=json.loads((ROOT/'configs/independent-composition-budget-v2.json').read_text())
                            group_plan.update(composition_label_budgets=[1,5],allocation_seeds=[0,1])
                            Path('budget.json').write_text(json.dumps(group_plan))
                        run='budget-fixture-'+unit
                        argv=['budget','--run-id',run,'--protocol','budget.json','--representation-cache','fake-native',
                              '--count-anchor','runs/independent-comparison/count-anchor','--readout-anchor','runs/independent-comparison/readout-anchor']
                        with patch.dict(os.environ,SLURM_JOB_ID='fixture-budget'),patch('sys.argv',argv):entry.main()
                        folder=Path('runs/calibration-budget')/run;done=json.loads((folder/'completed.json').read_text())
                        self.assertEqual(done['full_budget_prediction_anchors_verified'],sorted(axes['folds']))
                        rows=[json.loads(r) for r in (folder/'metrics.jsonl').read_text().splitlines()];self.assertEqual(len(rows),168)
                        allocations=[json.loads(r) for r in (folder/'allocations.jsonl').read_text().splitlines()]
                        self.assertEqual(len(allocations),24);self.assertEqual(done['unique_allocations_fitted'],len({a['case'] for a in allocations}))
                        for a in allocations:
                            self.assertEqual(a['budget_unit'],unit)
                            self.assertEqual(len(a['selected_mixture_ids']),a['calibration_libraries'])
                            self.assertEqual(a['calibration_libraries'],a['mixed_labels'])
                            if unit=='library':self.assertEqual(a['distinct_calibration_compositions'],min(a['mixed_labels'],5))
                            else:
                                self.assertEqual(a['calibration_libraries'],3*a['budget_value'])
                                self.assertEqual(a['distinct_calibration_compositions'],a['budget_value'])
                            self.assertFalse(set(a['query_ids'])&(set(a['reference_ids'])|set(a['selected_mixture_ids'])))
                        for name in axes['folds']:
                            self.assertEqual(len({a['case'] for a in allocations if a['fold']==name and a['mixed_labels']==15}),1)
                    broken=Path('runs/independent-comparison/count-anchor/M1/predictions.npz');broken.write_bytes(broken.read_bytes()+b'corrupt')
                    argv[argv.index(run)]='must-refuse'
                    with patch.dict(os.environ,SLURM_JOB_ID='fixture-budget'),patch('sys.argv',argv), \
                         patch('emfm.models.count_mixture.fit_count_mixture',side_effect=AssertionError('Anchor corruption must fail before fitting')):
                        with self.assertRaisesRegex(ValueError,'anchor artifact integrity'):entry.main()
                    self.assertFalse(Path('runs/calibration-budget/must-refuse').exists())
            finally:os.chdir(previous)
