from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from emfm.data.download import sha256_file
from emfm.data.geneformer_embeddings import measured_views
from emfm.models.native_view_readout import fit_native_views
from emfm.models.deconvolution_baselines import predict_ridge,predict_rbf


class NativeViewReadoutTests(unittest.TestCase):
    def test_outer_targets_never_change_selection_or_predictions_and_checkpoints_replay(self):
        rng=np.random.default_rng(4);views={'last':rng.normal(size=(12,5)),'penultimate':rng.normal(size=(12,4))}
        y=rng.dirichlet([2,2,2],size=12);groups=np.array(['g'+str(i//2) for i in range(12)])
        splits=[(np.arange(4),np.array([4,5])),(np.array([0,1,4,5]),np.array([2,3]))]
        final=np.arange(8);query=np.arange(8,12)
        a=fit_native_views(views,y,groups,splits,final,query,[.1,1],[.3,1])
        altered=y.copy();altered[query]=np.nan
        b=fit_native_views(views,altered,groups,splits,final,query,[.1,1],[.3,1])
        self.assertEqual(a[2],b[2])
        with tempfile.TemporaryDirectory() as temporary:
            for name,prediction in a[0].items():np.testing.assert_array_equal(prediction,b[0][name])
            for name,model in a[1].items():
                path=Path(temporary)/(name+'.npz');np.savez_compressed(path,**model)
                predict=predict_ridge if a[2][name]['selected']['kernel']=='linear' else predict_rbf
                with np.load(path,allow_pickle=False) as saved:actual=predict(views[name][query],{k:saved[k] for k in saved.files})
                np.testing.assert_allclose(actual,a[0][name],atol=1e-10,rtol=1e-10)
        with self.assertRaises(ValueError):fit_native_views(views,y,groups,[(query,[0])],final,query,[1],[1])
        with self.assertRaises(ValueError):fit_native_views(views,y,groups,[(final,final)],final,query,[1],[1])

    def test_interleaved_pools_are_removed_by_ids_without_guessing_missing_rows(self):
        axes={'sample_ids':np.array(['p1','b','p2','a']),'kinds':np.array(['reference-pooled','measured','reference-pooled','measured'])}
        views={'mean-last':np.arange(8).reshape(4,2),'mean-penultimate':np.arange(8,16).reshape(4,2)}
        actual=measured_views(views,axes,['a','b']);np.testing.assert_array_equal(actual['mean-last'],views['mean-last'][[3,1]])
        self.assertEqual(actual['concatenated-native-views'].shape,(2,4))
        for ids in (['a'],['a','a'],['a','missing']):
            with self.assertRaises(ValueError):measured_views(views,axes,ids)

    def test_full_six_fold_tiny_controller_records_every_prediction_checkpoint_and_hash(self):
        script=Path(__file__).resolve().parents[1]/'scripts/run_geneformer_readouts.py'
        spec=importlib.util.spec_from_file_location('tiny_gf_readout',script)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);previous=Path.cwd()
            try:
                os.chdir(root);Path('configs').mkdir();protocol=Path('configs/independent-cellmix-v1.json')
                plan={'mixtures':['mix'+str(i) for i in range(6)],'ridge_alphas':[.1,1],'rbf_bandwidths':[1]}
                protocol.write_text(json.dumps(plan));rng=np.random.default_rng(6)
                labels=np.r_[np.eye(3),rng.dirichlet([2,2,2],size=12)]
                groups=np.array(['pure'+str(i) for i in range(3)]+[name for name in plan['mixtures'] for _ in range(2)])
                ids=np.array(['s'+str(i) for i in range(15)]);features=rng.normal(size=(15,5))
                data={'sample_ids':ids,'labels':labels,'groups':groups};source={'config_sha256':'tiny-source'}
                folds={name:{'reference':np.arange(3),'training_mixture':np.flatnonzero((np.arange(15)>=3)&(groups!=name)),
                    'evaluation':np.flatnonzero(groups==name)} for name in plan['mixtures']}
                encoding={'dataset':'gse220605','model_version':'V1','source':{'protocol_sha256':sha256_file(protocol),
                    'source_config_sha256':'tiny-source'}}
                args=['readout','--representation-cache','synthetic','--run-id','tiny']
                with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'c'*40}),patch('sys.argv',args),redirect_stdout(io.StringIO()):
                    with patch('emfm.data.geneformer_embeddings.load_embedding_cache',return_value=(
                        {'mean-last':features,'mean-penultimate':features+.05},
                        {'sample_ids':ids,'kinds':np.array(['measured']*15)},encoding,{'config_sha256':'tiny-encoded'})),\
                         patch('emfm.data.independent_task.load_independent_cache',return_value=(data,folds,source)):module.main()
                output=Path('runs/geneformer-comparison/tiny');done=json.loads((output/'completed.json').read_text())
                self.assertEqual(done['eligible_folds'],6)
                rows=[json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows),24);self.assertEqual(len({r['fold'] for r in rows}),6)
                self.assertTrue(all(r['checkpoint_replay_verified'] for r in rows))
                for name,asset in done['artifacts'].items():
                    path=output/name;self.assertEqual(path.stat().st_size,asset['size']);self.assertEqual(sha256_file(path),asset['sha256'])
            finally:os.chdir(previous)

    def test_full_eight_fold_cellbench_uses_original_pure_validation_roles(self):
        from test_cellbench_task import protocol
        from test_cellbench_embedding import make_cache
        repository=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('tiny_gf_cellbench',repository/'scripts/run_geneformer_readouts.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        plan=protocol();head=json.loads((repository/'configs/cellbench-strong-readout-v1.json').read_text())
        head['alphas']=[.1,1];head['rbf_bandwidths']=[1]
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data,cache,ids,_=make_cache(root,plan,repeats=2);previous=Path.cwd()
            try:
                os.chdir(root);Path('configs').mkdir();counts=Path('configs/cellbench-counts-pilot-v1.json')
                counts.write_text(json.dumps(plan));Path('configs/cellbench-strong-readout-v1.json').write_text(json.dumps(head))
                with np.load(cache/'embeddings.npz',allow_pickle=False) as original:features=original['embeddings']
                encoding={'dataset':'cellbench','model_version':'V1','source':{'protocol_sha256':sha256_file(counts),
                    'source_config_sha256':'tiny-source'}}
                args=['readout','--representation-cache','synthetic','--run-id','tiny']
                with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'d'*40}),patch('sys.argv',args),redirect_stdout(io.StringIO()):
                    with patch('emfm.data.geneformer_embeddings.load_embedding_cache',return_value=(
                        {'mean-last':features,'mean-penultimate':features+.05},
                        {'sample_ids':np.array(ids),'kinds':np.array(['measured']*len(ids))},encoding,{'config_sha256':'tiny-encoded'})),\
                         patch('emfm.data.cellbench_task.load_cellbench_cache',return_value=(data,{}, {'config_sha256':'tiny-source'})):module.main()
                output=Path('runs/geneformer-comparison/tiny');done=json.loads((output/'completed.json').read_text())
                self.assertEqual(done['eligible_folds'],8)
                rows=[json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows),32)
                for path in output.glob('*/split.json'):
                    split=json.loads(path.read_text());inner=split['inner'][0]
                    self.assertFalse(set(inner['training'])&set(inner['validation']))
                    self.assertFalse(set(split['final'])&set(split['query']))
                    self.assertTrue(set(inner['training'])|set(inner['validation'])<=set(split['final']))
                for name,asset in done['artifacts'].items():self.assertEqual(sha256_file(output/name),asset['sha256'])
            finally:os.chdir(previous)


if __name__=='__main__':unittest.main()
