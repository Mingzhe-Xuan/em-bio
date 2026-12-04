import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parents[1]


class NativeInputEntryTests(unittest.TestCase):
    def test_exact_rows_label_free_metadata_and_native_empty_row_drop_refusal(self):
        try:
            from datasets import Dataset,load_from_disk
            import pandas
        except ImportError:
            self.skipTest('Optional pandas/datasets integration-test dependencies absent')
        spec=importlib.util.spec_from_file_location('native_gf_inputs_entry',ROOT/'scripts/prepare_geneformer_inputs.py')
        entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
        class AnnData:
            def __init__(self,x,obs,var):self.x,self.obs,self.var=x,obs,var
            def write_h5ad(self,path):
                self.assert_columns=set(self.obs.columns)
                if self.assert_columns!={'sample_id','kind','n_counts'}:raise AssertionError('Tokenizer metadata must not contain target fractions')
                with path.open('wb') as f:np.savez(f,x=self.x.toarray(),ids=self.obs['sample_id'].to_numpy(dtype=str),kinds=self.obs['kind'].to_numpy(dtype=str))
        class Tokenizer:
            drop=False
            def __init__(self,custom_attr_name_dict,nproc,chunk_size,model_version):
                self.model_input_size=2048 if model_version=='V1' else 4096;self.special_token=model_version=='V2'
                self.collapse_gene_ids=True;self.keep_counts=False
                self.gene_mapping_dict={g:g for g in ('ENSG1','ENSG2','ENSG3')};self.gene_token_dict={g:i+3 for i,g in enumerate(self.gene_mapping_dict)}
            def tokenize_anndata(self,path):
                with np.load(path,allow_pickle=False) as z:ids=z['ids'].tolist();kinds=z['kinds'].tolist()
                if self.drop:ids=ids[:-1];kinds=kinds[:-1]
                return [[3,4,5] for _ in ids],{'sample_id':ids,'kind':kinds},[]
            def create_dataset(self,cells,metadata,counts):return Dataset.from_dict({**metadata,'input_ids':cells,'length':[len(x) for x in cells]})
        blocks=[{'name':t,'counts':sparse.csr_matrix([[1,2,3],[3,2,1],[4,4,4]]),'gene_ids':np.asarray(['ENSG1','ENSG2','ENSG3']),
                 'sample_ids':[t+':a',t+':b',t+':pool'],'kinds':['measured','measured','reference-pooled']} for t in ('celseq2','sortseq')]
        previous=Path.cwd()
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            try:
                os.chdir(directory);dictionary=Path('symbols.pkl');dictionary.write_bytes(pickle.dumps({'A':'ENSG1'}))
                gf=types.SimpleNamespace(__file__=str(Path('native/__init__.py')),TranscriptomeTokenizer=Tokenizer,
                    ENSEMBL_DICTIONARY_FILE=dictionary,ENSEMBL_DICTIONARY_FILE_30M=dictionary)
                with patch.dict('sys.modules',{'anndata':types.SimpleNamespace(AnnData=AnnData),'geneformer':gf}), \
                     patch('emfm.data.geneformer_inputs.verify_native_install',return_value={'revision':'fixture'}), \
                     patch('emfm.data.geneformer_inputs.original_task_blocks',return_value=(blocks,{'protocol_sha256':'fixture'})), \
                     patch.dict(os.environ,SLURM_JOB_ID='synthetic',EMFM_JOB_SOURCE_COMMIT='synthetic'),contextlib.redirect_stdout(io.StringIO()):
                    for version in ('V1','V2'):
                        with patch('sys.argv',['entry','--dataset','cellbench','--model-version',version,'--run-id',version]):entry.main()
                        folder=Path('runs/geneformer-inputs')/version;done=json.loads((folder/'completed.json').read_text())
                        self.assertEqual((done['measured_samples'],done['pure_reference_pools']),(4,2))
                        data=load_from_disk(str(folder/'tokens.dataset'));self.assertEqual(data['sample_id'],sum((b['sample_ids'] for b in blocks),[]))
                        self.assertEqual(set(data.column_names),{'sample_id','kind','input_ids','length'})
                        self.assertEqual(done['tokenizer']['model_input_size'],2048 if version=='V1' else 4096)
                        Path('logs').mkdir(exist_ok=True)
                        Path('logs/job-synthetic-status.json').write_text(json.dumps({'exit_code':0,'source_commit':'synthetic'}))
                        from emfm.data.geneformer_inputs import load_native_token_cache
                        loaded,axes,_,_=load_native_token_cache(folder)
                        self.assertEqual(loaded['sample_id'],axes['sample_ids'].tolist())
                        artifact=folder/'axes.npz'
                        artifact.write_bytes(artifact.read_bytes()+b'corrupt')
                        with patch('datasets.load_from_disk',side_effect=AssertionError('Corruption must be rejected before Arrow parsing')):
                            with self.assertRaisesRegex(ValueError,'integrity'):load_native_token_cache(folder)
                    Tokenizer.drop=True
                    with patch('sys.argv',['entry','--dataset','cellbench','--model-version','V2','--run-id','dropped']):
                        with self.assertRaisesRegex(ValueError,'survive'):entry.main()
                    self.assertFalse(Path('runs/geneformer-inputs/dropped/completed.json').exists())
            finally:os.chdir(previous)
