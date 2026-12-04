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
from emfm.models.deconvolution_baselines import log_library_counts,predict_ridge,predict_rbf
from test_independent_truth import synthetic_table

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('independent_counts',ROOT/'scripts/run_independent_counts.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class IndependentEntryTests(unittest.TestCase):
    def test_complete_six_fold_entry_and_readout_checkpoint_replay(self):
        samples=[c+'_'+str(i) for c in ('Jurkat','Thp1','BT474','MCF7','T47D','hMSC') for i in (1,2,3)]
        samples+=['Mix'+str(m)+'_'+r for m in range(1,7) for r in 'abc']
        axes=independent_sample_axes(samples,cell_number_truth(synthetic_table()))
        counts=np.rint(axes['labels']*1000+2)
        data={'values':counts,'labels':axes['labels'],'groups':axes['groups'],'pure_components':axes['pure_components'],
              'gene_ids':np.asarray(['g'+str(i) for i in range(6)]),'sample_ids':np.asarray(samples)}
        plan=json.loads((ROOT/'configs/independent-cellmix-v1.json').read_text());plan.update(ridge_alphas=[.1,10],rbf_bandwidths=[1.],count_max_iter=200)
        previous=Path.cwd()
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            try:
                os.chdir(directory);Path('plan.json').write_text(json.dumps(plan))
                with patch('emfm.data.independent_task.load_independent_cache',return_value=(data,axes['folds'],{'config_sha256':'synthetic'})),patch.dict(os.environ,SLURM_JOB_ID='synthetic',EMFM_JOB_SOURCE_COMMIT='synthetic'),patch('sys.argv',['counts','--protocol','plan.json','--run-id','synthetic']),contextlib.redirect_stdout(io.StringIO()):
                    module.main()
                folder=Path('runs/independent-comparison/synthetic');done=json.loads((folder/'completed.json').read_text())
                self.assertEqual(done['eligible_folds'],6)
                rows=[json.loads(r) for r in (folder/'metrics.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows),66);self.assertEqual({r['fold'] for r in rows},set(plan['mixtures']))
                for mixture,fold in axes['folds'].items():
                    sub=folder/mixture;selection=json.loads((sub/'selection.json').read_text())
                    self.assertEqual(len(selection['final_rows']),33)
                    self.assertTrue(all(r['validation_compositions']==5 for r in selection['choices']))
                    with np.load(sub/'raw_readout_model.npz',allow_pickle=False) as z:model={k:z[k] for k in z.files}
                    predict=predict_ridge if selection['selected']['kernel']=='linear' else predict_rbf
                    replay=predict(log_library_counts(counts)[fold['evaluation']],model)
                    with np.load(sub/'predictions.npz',allow_pickle=False) as z:
                        self.assertEqual(len(z['cell_ids']),3)
                        np.testing.assert_allclose(replay,z['raw_all_nested_readout'])
                        np.testing.assert_allclose(z['squarem_cell_calibrated'].sum(axis=1),1)
                from emfm.models.count_mixture import fit_count_mixture
                observed=[]
                def only_accelerated(*args,**kwargs):
                    observed.append(kwargs['solver']);self.assertEqual(kwargs['solver'],'squarem')
                    return fit_count_mixture(*args,**kwargs)
                with patch('emfm.data.independent_task.load_independent_cache',return_value=(data,axes['folds'],{'config_sha256':'synthetic'})),patch.dict(os.environ,SLURM_JOB_ID='synthetic',EMFM_JOB_SOURCE_COMMIT='synthetic'),patch('sys.argv',['counts','--protocol','plan.json','--run-id','standalone','--squarem-only']),patch('emfm.models.count_mixture.fit_count_mixture',side_effect=only_accelerated),patch('emfm.models.composition_readout.fit_composition_readout',side_effect=AssertionError('Standalone EM must not run readout selection')),contextlib.redirect_stdout(io.StringIO()):
                    module.main()
                standalone=Path('runs/independent-comparison/standalone')
                self.assertEqual(len(observed),18)
                rows=[json.loads(r) for r in (standalone/'metrics.jsonl').read_text().splitlines()];self.assertEqual(len(rows),18)
                for mixture in axes['folds']:
                    with np.load(folder/mixture/'predictions.npz',allow_pickle=False) as before,np.load(standalone/mixture/'predictions.npz',allow_pickle=False) as after:
                        for key in after.files:np.testing.assert_array_equal(before[key],after[key])
                    self.assertFalse((standalone/mixture/'selection.json').exists())
            finally:os.chdir(previous)
