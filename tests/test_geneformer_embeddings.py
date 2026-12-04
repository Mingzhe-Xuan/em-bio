import copy
import json
import os
import importlib.util
import io
from pathlib import Path
import tempfile
from contextlib import redirect_stdout
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from emfm.data.download import sha256_file
from emfm.data.geneformer_embeddings import successful_record,native_view_names,validate_embedding_axes,verify_native_gate,load_embedding_cache


class NativeEmbeddingCacheTests(unittest.TestCase):
    def record(self,directory,config,files,extra):
        directory.mkdir();(directory/'config.json').write_text(json.dumps(config))
        done={**config,**extra,'config_sha256':sha256_file(directory/'config.json'),'artifacts':{}}
        for name,values in files.items():
            path=directory/name
            if name.endswith('.npz'):np.savez_compressed(path,**values)
            else:path.write_text(json.dumps(values))
            done['artifacts'][name]={'size':path.stat().st_size,'sha256':sha256_file(path)}
        (directory/'completed.json').write_text(json.dumps(done));Path('logs').mkdir(exist_ok=True)
        Path('logs/job-'+config['job_id']+'-status.json').write_text(json.dumps({
            'job_id':config['job_id'],'source_commit':config['commit'],'exit_code':0}))

    def test_complete_view_contract_rejects_extra_missing_nonfinite_or_duplicate_axes(self):
        for version,width in (('V1',256),('V2',768)):
            axes={'sample_ids':np.array(['s2','s1','pool']),'kinds':np.array(['measured','measured','reference-pooled'])}
            views={name:np.ones((3,width),dtype=np.float32) for name in native_view_names(version)}
            validate_embedding_axes(views,axes,version)
            for change in ('missing','extra','nonfinite','shape'):
                bad=copy.deepcopy(views);key=next(iter(bad))
                if change=='missing':bad.pop(key)
                elif change=='extra':bad['unregistered']=bad[key]
                elif change=='shape':bad[key]=bad[key][:-1]
                else:bad[key][0,0]=np.nan
                with self.assertRaises(ValueError):validate_embedding_axes(bad,axes,version)
            for key,value in [('sample_ids',['s2','s2','pool']),('kinds',['measured','label','reference-pooled'])]:
                with self.assertRaises(ValueError):validate_embedding_axes(views,{**axes,key:np.array(value)},version)

    def test_gate_binds_exact_inputs_model_axes_and_independent_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);previous=Path.cwd()
            try:
                os.chdir(root);manifest=root/'publisher.json';manifest.write_text('{"synthetic":true}')
                inputs={'model_version':'V1','dataset':'cellbench','config_sha256':'input-a'}
                config={'commit':'a'*40,'job_id':'tiny1','sample_ids':['s1','s2'],'model_version':'V1','dataset':'cellbench',
                    'input_config_sha256':'input-a','asset_manifest_sha256':sha256_file(manifest)}
                arrays={name:np.ones((2,256),dtype=np.float32) for name in native_view_names('V1')}
                self.record(root/'gate',config,{'native_replay.npz':arrays},{'native_loader_replay_verified':True,
                    'maximum_native_loader_difference':{name:0.0 for name in arrays},'strict_loading':{'all_serialized_tensors_retained_exactly':True}})
                replay,_=verify_native_gate(root/'gate',inputs,manifest,['s1','s2','pool']);self.assertEqual(set(replay),set(arrays))
                for field,value in [('config_sha256','different'),('model_version','V2'),('dataset','gse220605')]:
                    with self.assertRaises(ValueError):verify_native_gate(root/'gate',{**inputs,field:value},manifest,['s1','s2','pool'])
                with self.assertRaises(ValueError):verify_native_gate(root/'gate',inputs,manifest,['s2','s1','pool'])
                manifest.write_text('{"synthetic":"different"}')
                with self.assertRaises(ValueError):verify_native_gate(root/'gate',inputs,manifest,['s1','s2','pool'])
                status=Path('logs/job-tiny1-status.json');s=json.loads(status.read_text());s['exit_code']=143;status.write_text(json.dumps(s))
                with self.assertRaises(ValueError):successful_record(root/'gate')
            finally:os.chdir(previous)

    def test_cache_keeps_explicit_interleaved_axes_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);previous=Path.cwd()
            try:
                os.chdir(root);config={'commit':'b'*40,'job_id':'tiny2','dataset':'gse220605','model_version':'V1'}
                axes={'sample_ids':np.array(['s2','pool','s1']),'kinds':np.array(['measured','reference-pooled','measured'])}
                views={name:np.arange(768,dtype=np.float32).reshape(3,256) for name in native_view_names('V1')}
                self.record(root/'cache',config,{'embeddings.npz':views,'axes.npz':axes,'loading.json':{}},
                    {'native_replay_verified':True,'total_samples':3,'measured_samples':2,'pure_reference_pools':1})
                actual,ids,_,_=load_embedding_cache(root/'cache');np.testing.assert_array_equal(ids['sample_ids'],axes['sample_ids'])
                for name in views:np.testing.assert_array_equal(actual[name],views[name])
                path=root/'cache/config.json';original=path.read_bytes();path.write_bytes(original+b' ')
                with self.assertRaises(ValueError):load_embedding_cache(root/'cache')
                path.write_bytes(original);path=root/'cache/embeddings.npz';path.write_bytes(path.read_bytes()[:-1])
                with self.assertRaises(ValueError):load_embedding_cache(root/'cache')
            finally:os.chdir(previous)

    def test_full_tiny_encoder_writes_complete_replay_checked_cache_without_labels(self):
        script=Path(__file__).resolve().parents[1]/'scripts/encode_geneformer.py'
        spec=importlib.util.spec_from_file_location('tiny_geneformer_encoder',script)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);previous=Path.cwd()
            try:
                os.chdir(root);manifest=root/'publisher.json';manifest.write_text('{"synthetic":true}')
                ids=np.array(['s1','s2','pool']);axes={'sample_ids':ids,'kinds':np.array(['measured','measured','reference-pooled'])}
                input_config={'dataset':'gse220605','model_version':'V1','source':{'protocol_sha256':'fixed-tiny'}}
                input_done={**input_config,'config_sha256':'tiny-input','measured_samples':2,'pure_reference_pools':1}
                config={'commit':'a'*40,'job_id':'integration','sample_ids':ids[:2].tolist(),**input_config,
                    'input_config_sha256':'tiny-input','asset_manifest_sha256':sha256_file(manifest)}
                views={name:np.ones((3,256),dtype=np.float32) for name in native_view_names('V1')}
                self.record(root/'gate',config,{'native_replay.npz':{k:v[:2] for k,v in views.items()}},
                    {'native_loader_replay_verified':True,'maximum_native_loader_difference':{k:0 for k in views},
                     'strict_loading':{'all_serialized_tensors_retained_exactly':True}})
                cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,reset_peak_memory_stats=lambda:None,
                    synchronize=lambda:None,max_memory_allocated=lambda:123,get_device_name=lambda _: 'synthetic')
                fake_geneformer=SimpleNamespace(__file__=str(root/'fake.py'),TranscriptomeTokenizer=lambda **_: object())
                argv=['encode','--input-dir','inputs','--model-dir','model','--asset-manifest',str(manifest),
                    '--integration-dir',str(root/'gate'),'--run-id','tiny']
                with patch.dict(os.environ,{'SLURM_JOB_ID':'encoder','EMFM_JOB_SOURCE_COMMIT':'b'*40}),patch('sys.argv',argv),redirect_stdout(io.StringIO()):
                    with patch.dict('sys.modules',{'torch':SimpleNamespace(cuda=cuda),'geneformer':fake_geneformer}),\
                         patch('emfm.data.geneformer_inputs.verify_native_install',return_value={'synthetic':True}),\
                         patch('emfm.data.geneformer_inputs.load_native_token_cache',return_value=([{}, {}, {}],axes,input_config,input_done)),\
                         patch('emfm.models.geneformer_embedding.load_native_geneformer',return_value=(object(),{'synthetic':True})),\
                         patch('emfm.models.geneformer_embedding.extract_native_geneformer',return_value=views):module.main()
                Path('logs/job-encoder-status.json').write_text(json.dumps({'job_id':'encoder','source_commit':'b'*40,'exit_code':0}))
                output=Path('runs/geneformer-embeddings/tiny');actual,actual_axes,_,done=load_embedding_cache(output)
                self.assertEqual(done['total_samples'],3);self.assertEqual(done['peak_cuda_allocated_bytes'],123)
                np.testing.assert_array_equal(actual_axes['sample_ids'],ids)
                self.assertTrue(done['native_replay_verified']);self.assertEqual(set(actual),set(views))
                with patch.dict(os.environ,{'SLURM_JOB_ID':'encoder'}),patch('sys.argv',argv):
                    with self.assertRaises(FileExistsError):module.main()
            finally:os.chdir(previous)


if __name__=='__main__':unittest.main()
