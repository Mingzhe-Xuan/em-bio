import copy
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

import test_pseudomixture_task as tasks
from emfm.data.download import sha256_file
from emfm.models.deconvolution_baselines import log_library_counts


ROOT=Path(__file__).resolve().parents[1]


def features(counts):
    x=log_library_counts(counts)
    return {'mean-last':x,'mean-penultimate':x**.5,'concatenated-native-views':np.c_[x,x**.5]}


class TinyEncoder:
    version='V1';loading={'fixture':True};installed={'fixture':True}
    def __init__(self,*args,**kwargs):self.native_gate=None
    def encode(self,counts,genes,ids):
        spaces=features(counts)
        if self.native_gate is None:
            self.native_gate={'same_token_author_extractor_replay':True,'sample_ids':ids[:2],
                'reference_views':{k:v[:2] for k,v in spaces.items() if k!='concatenated-native-views'}}
        return spaces,{'sample_ids':ids,'token_sha256':'t'*64}


class NativePseudoControllerTests(unittest.TestCase):
    def entry(self):
        spec=importlib.util.spec_from_file_location('native_pseudo_entry',ROOT/'scripts/run_geneformer_pseudomixtures.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

    def inputs(self,dataset):
        folds,source=tasks.PseudomixtureTaskTests().folds(dataset);ids=[];blocks=[]
        for f in folds:
            if str(f['sample_ids'][0]) in ids:continue
            ids.extend(f['sample_ids'].tolist());blocks.append(f['counts'].toarray())
        all_features=features(np.concatenate(blocks));all_features.pop('concatenated-native-views')
        axes={'sample_ids':np.asarray(ids),'kinds':np.asarray(['measured']*len(ids))}
        encoding={'dataset':dataset,'source':source,'model_version':'V1','asset_manifest_sha256':sha256_file('assets.json'),
            'input_directory':'input','integration_directory':'integration','integration_config_sha256':'g'*64}
        return folds,source,(all_features,axes,encoding,{'config_sha256':'e'*64})

    def test_complete_original_scopes_checkpoint_and_outer_target_independence(self):
        torch.set_num_threads(1);entry=self.entry()
        with tasks.original_task_directory():
            plan=json.loads((ROOT/'configs/pseudomixture-readout-v1.json').read_text())
            plan['synthesis'].update(samples=64,pure_per_component=2);plan['head'].update(hidden_widths=[8],steps=[2,8],batch_size=16)
            Path('protocol.json').write_text(json.dumps(plan));Path('assets.json').write_text(json.dumps({'variant':'Geneformer-V1-10M'}))
            Path('phase.json').write_bytes((ROOT/'configs/durable-output-phase-v1.json').read_bytes())
            for dataset,n in (('cellbench',8),('gse220605',6)):
                folds,source,cache=self.inputs(dataset)
                for changed in (False,True):
                    current=copy.deepcopy(folds)
                    if changed:
                        for f in current:
                            f['labels']=f['labels'].copy();f['labels'][f['query']]=1/f['labels'].shape[1]
                    name=dataset+('_changed' if changed else '')
                    argv=['native','--dataset',dataset,'--representation-cache','representation','--model-dir','model',
                        '--asset-manifest','assets.json','--run-id',name,'--protocol','protocol.json','--durable-budget','phase.json','--device','cpu']
                    with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'a'*40}),patch('sys.argv',argv), \
                         patch('emfm.data.pseudomixture_task.load_pseudomixture_task',return_value=(current,source)), \
                         patch('emfm.data.geneformer_embeddings.load_embedding_cache',return_value=cache), \
                         patch('emfm.data.geneformer_inputs.load_native_token_cache',return_value=(None,cache[1],None,{'model_version':'V1'})), \
                         patch('emfm.data.geneformer_embeddings.verify_native_gate',return_value=({}, {'config_sha256':'g'*64})), \
                         patch('emfm.models.pseudo_geneformer.NativePseudoGeneformer',TinyEncoder), \
                         patch('shutil.disk_usage',return_value=type('Free',(),{'free':2**40})()),redirect_stdout(io.StringIO()):
                        entry.main()
                    output=Path('runs/native-pseudomixture-control')/name;done=json.loads((output/'completed.json').read_text())
                    self.assertEqual(done['eligible_folds'],n);self.assertTrue(done['native_pseudo_author_replay_verified'])
                    rows=json.loads((output/'metrics.json').read_text());self.assertEqual(len(rows),n*4)
                    self.assertEqual(sum(r['model']=='native-inner-selected' for r in rows),n)
                    self.assertEqual(done['durable_output_budget']['kind'],'native-pseudomixture-control')
                    for rel,asset in done['artifacts'].items():
                        self.assertEqual((output/rel).stat().st_size,asset['size']);self.assertEqual(sha256_file(output/rel),asset['sha256'])
                    for f in current:
                        folder=output/f['name']
                        self.assertIn(json.loads((folder/'selection.json').read_text())['selected']['view'],features(f['counts']))
                        with np.load(folder/'inner_recipes.npz',allow_pickle=False) as z:
                            self.assertTrue(set(z['source_reference_ids'].ravel())<=set(f['sample_ids'][f['inner_reference']]))
                        if changed:
                            first=Path('runs/native-pseudomixture-control')/dataset/f['name']
                            self.assertEqual(json.loads((first/'selection.json').read_text()),json.loads((folder/'selection.json').read_text()))
                            for rel in ('head.npz','predictions.npz','fixed_view_predictions.npz','inner_features.npz','final_features.npz'):
                                with np.load(first/rel,allow_pickle=False) as a,np.load(folder/rel,allow_pickle=False) as b:
                                    for key in a.files:
                                        if key!='nominal_fractions':np.testing.assert_array_equal(a[key],b[key])

    def test_source_mismatch_refuses_before_native_model_or_training(self):
        entry=self.entry()
        with tasks.original_task_directory():
            Path('assets.json').write_text(json.dumps({'variant':'Geneformer-V1-10M'}));Path('protocol.json').write_bytes((ROOT/'configs/pseudomixture-readout-v1.json').read_bytes())
            folds,source,cache=self.inputs('cellbench');cache[2]['source']={**source,'protocol_sha256':'bad'}
            with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'a'*40}), \
                    patch('sys.argv',['entry','--dataset','cellbench','--representation-cache','representation','--model-dir','model','--asset-manifest','assets.json','--run-id','unused','--protocol','protocol.json','--device','cpu']), \
                    patch('emfm.data.pseudomixture_task.load_pseudomixture_task',return_value=(folds,source)), \
                    patch('emfm.data.geneformer_embeddings.load_embedding_cache',return_value=cache), \
                    patch('emfm.models.pseudo_geneformer.NativePseudoGeneformer',side_effect=AssertionError('Must not load model')):
                with self.assertRaisesRegex(ValueError,'Exact original task'):entry.main()
            self.assertFalse(Path('runs').exists())


if __name__=='__main__':unittest.main()
