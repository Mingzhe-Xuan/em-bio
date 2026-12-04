import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch
import numpy as np
from emfm.data.download import sha256_file
from emfm.data.independent_embedding import load_independent_representation
from emfm.data.independent_mixture import cell_number_truth,independent_sample_axes
from test_independent_truth import synthetic_table

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('independent_reps',ROOT/'scripts/run_independent_representations.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class RepresentationEntryTests(unittest.TestCase):
    def test_six_fold_fixed_spaces_joint_selection_replay_and_cache_integrity(self):
        self._run_entry(False)

    def test_actual_input_control_keeps_encoded_selection_separate(self):
        self._run_entry(True)

    def _run_entry(self,input_control):
        samples=[c+'_'+str(i) for c in ('Jurkat','Thp1','BT474','MCF7','T47D','hMSC') for i in (1,2,3)]
        samples+=['Mix'+str(m)+'_'+r for m in range(1,7) for r in 'abc']
        axes=independent_sample_axes(samples,cell_number_truth(synthetic_table()));counts=np.rint(axes['labels']*1000+2)
        data={'values':counts,'labels':axes['labels'],'groups':axes['groups'],'sample_ids':np.asarray(samples),'gene_ids':np.asarray(['g'+str(i) for i in range(6)])}
        plan=json.loads((ROOT/'configs/independent-cellmix-v1.json').read_text());plan.update(ridge_alphas=[.1,10],rbf_bandwidths=[1.])
        previous=Path.cwd()
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            try:
                os.chdir(directory);Path('plan.json').write_text(json.dumps(plan));cache=Path('cache');cache.mkdir();Path('logs').mkdir()
                rng=np.random.default_rng(15);embedding=np.column_stack([axes['labels'],rng.normal(size=(36,2))])
                np.savez_compressed(cache/'embeddings.npz',embeddings=embedding,cell_ids=np.asarray(samples),pooled_embeddings=np.zeros((6,8)),pooled_ids=np.asarray(plan['component_order']))
                np.savez_compressed(cache/'vocabulary.npz',source_gene_ids=data['gene_ids'],symbols=np.asarray(['A','B','C']),source_gene_to_feature=np.asarray([0,1,2,-1,-1,-1]),visible_mask=np.asarray([1,1,1,0,0,0],dtype=bool))
                (cache/'loading.json').write_text('{}');config={'commit':'synthetic','protocol_sha256':sha256_file('plan.json'),'model_dir':'models/fixture'};(cache/'config.json').write_text(json.dumps(config))
                done={'commit':'synthetic','job_id':'synthetic-cache','config_sha256':sha256_file(cache/'config.json'),'layout':{'cell':6,'dataset':2},
                      'artifacts':{name:{'size':(cache/name).stat().st_size,'sha256':sha256_file(cache/name)} for name in ('embeddings.npz','vocabulary.npz','loading.json')}}
                (cache/'completed.json').write_text(json.dumps(done));Path('logs/job-synthetic-cache-status.json').write_text(json.dumps({'exit_code':0,'source_commit':'synthetic'}))
                argv=['reps','--protocol','plan.json','--representation-cache','cache','--run-id','synthetic']
                if input_control:
                    shutil.copytree(cache,'original')
                    weights=np.column_stack([np.ones(36),counts[:,:3]/counts[:,:3].sum(axis=1,keepdims=True)])
                    np.savez_compressed(cache/'native_inputs.npz',token_ids=np.tile([0,0,1,2],(36,1)),weights=weights,masks=np.zeros(weights.shape,dtype=bool),cell_ids=np.asarray(samples),protein_rows=np.asarray(3))
                    config['save_native_inputs']=True;(cache/'config.json').write_text(json.dumps(config));done['config_sha256']=sha256_file(cache/'config.json')
                    done['artifacts']['native_inputs.npz']={'size':(cache/'native_inputs.npz').stat().st_size,'sha256':sha256_file(cache/'native_inputs.npz')};(cache/'completed.json').write_text(json.dumps(done))
                    argv+=['--native-input-features','--reference-representation-cache','original']
                with patch('emfm.data.independent_task.load_independent_cache',return_value=(data,axes['folds'],{})),patch.dict(os.environ,SLURM_JOB_ID='synthetic',EMFM_JOB_SOURCE_COMMIT='synthetic'),patch('sys.argv',argv),contextlib.redirect_stdout(io.StringIO()):module.main()
                output=Path('runs/independent-comparison/synthetic')
                metrics=[json.loads(r) for r in (output/'metrics.jsonl').read_text().splitlines()]
                self.assertEqual(len(metrics),42 if input_control else 36);self.assertTrue(all(r['checkpoint_replay_verified'] for r in metrics))
                if input_control:self.assertEqual(json.loads((output/'config.json').read_text())['native_input_replay']['maximum_absolute_embedding_difference'],0)
                for mixture in plan['mixtures']:
                    selection=json.loads((output/mixture/'selection.json').read_text());chosen=selection['native-inner-selected']['selected_feature_space']
                    native=['native-cell','native-full','native-dataset']
                    self.assertEqual(selection[chosen]['selected']['validation_macro_mse'],min(selection[k]['selected']['validation_macro_mse'] for k in native))
                    with np.load(output/mixture/'predictions.npz',allow_pickle=False) as z:np.testing.assert_array_equal(z['native-inner-selected'],z[chosen])
                with self.assertRaises(ValueError):load_independent_representation(cache,sha256_file('plan.json'),samples[::-1])
                (cache/'loading.json').write_text('tamper')
                with self.assertRaises(ValueError):load_independent_representation(cache,sha256_file('plan.json'),samples)
            finally:os.chdir(previous)
