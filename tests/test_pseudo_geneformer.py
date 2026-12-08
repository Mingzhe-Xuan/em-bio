from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse
import torch

from emfm.models.pseudo_geneformer import NativePseudoGeneformer


class Rows(dict):
    @property
    def column_names(self):return list(self.keys())
    def __len__(self):return len(self['sample_id'])
    def select(self,rows):return Rows({k:[v[i] for i in rows] for k,v in self.items()})


class PseudoGeneformerTests(unittest.TestCase):
    def test_label_free_native_tokens_all_views_oracle_and_dropped_row_refusal(self):
        class AnnData:
            def __init__(self,x,obs,var):self.x,self.obs,self.var=x,obs,var
            def write_h5ad(self,path):
                if set(self.obs.columns)!={'sample_id','kind','n_counts'}:raise AssertionError('Labels must not enter tokenizer')
                with path.open('wb') as f:np.savez(f,ids=self.obs['sample_id'].to_numpy(dtype=str),kinds=self.obs['kind'].to_numpy(dtype=str))
        class Tokenizer:
            model_input_size=4096;special_token=True;drop=False
            gene_mapping_dict={g:g for g in ('ENSG1','ENSG2','ENSG3')}
            gene_token_dict={'<pad>':0,'ENSG1':3,'ENSG2':4,'ENSG3':5}
            def tokenize_anndata(self,path):
                with np.load(path,allow_pickle=False) as z:ids=z['ids'].tolist();kinds=z['kinds'].tolist()
                if self.drop:ids=ids[:-1];kinds=kinds[:-1]
                return [[3,4,5] for _ in ids],{'sample_id':ids,'kind':kinds},[]
            def create_dataset(self,cells,metadata,counts):return Rows({**metadata,'input_ids':cells,'length':[len(x) for x in cells]})
        calls=[]
        def native(model,data,**kwargs):
            calls.append(kwargs);return torch.full((len(data),768),float(kwargs['layer_to_quant'])+(kwargs['emb_mode']=='cls'))
        def extract(model,data,tokenizer,version,**kwargs):
            return {mode+'-'+layer:np.full((len(data),768),12+offset+(mode=='cls'),dtype=np.float32)
                for offset,layer in ((0,'last'),(-1,'penultimate')) for mode in ('mean','cls')}
        gf=types.ModuleType('geneformer');emb=types.SimpleNamespace(get_embs=native)
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict('sys.modules',{'geneformer':gf,'geneformer.emb_extractor':emb,'anndata':types.SimpleNamespace(AnnData=AnnData)}), \
                patch('emfm.models.geneformer_embedding.extract_native_geneformer',side_effect=extract):
            encoder=NativePseudoGeneformer.__new__(NativePseudoGeneformer)
            encoder.directory=Path(directory);encoder.mapping={};encoder.tokenizer=Tokenizer();encoder.version='V2';encoder.width=768
            encoder.model=types.SimpleNamespace(config=types.SimpleNamespace(num_hidden_layers=12));encoder.batch_size=4;encoder.native_gate=None
            x=sparse.csr_matrix([[1,2,3],[3,2,1],[2,3,1]]);genes=['ENSG1','ENSG2','ENSG3'];ids=['p0','p1','p2']
            views,record=encoder.encode(x,genes,ids)
            self.assertEqual(len(views),5);self.assertEqual(views['concatenated-native-views'].shape,(3,3072))
            self.assertEqual(record['sample_ids'],ids);self.assertEqual(len(record['token_sha256']),64)
            self.assertTrue(encoder.native_gate['same_token_author_extractor_replay'])
            self.assertTrue(all(d==0 for d in encoder.native_gate['maximum_author_extractor_difference'].values()))
            self.assertEqual(len(calls),4);self.assertTrue(all(c['forward_batch_size']==1 for c in calls))
            again,second=encoder.encode(x,genes,ids);self.assertEqual(record['token_sha256'],second['token_sha256']);self.assertEqual(len(calls),4)
            for name in views:np.testing.assert_array_equal(views[name],again[name])
            with self.assertRaisesRegex(ValueError,'unique'):encoder.encode(x,genes,['p0','p0','p2'])
            encoder.tokenizer.drop=True
            with self.assertRaisesRegex(ValueError,'survive'):encoder.encode(x,genes,ids)

    def test_constructor_requires_allocated_single_gpu_before_resource_loading(self):
        with patch('torch.cuda.device_count',return_value=0),patch.dict('sys.modules',{'geneformer':types.ModuleType('geneformer')}):
            with self.assertRaisesRegex(ValueError,'One allocated CUDA'):NativePseudoGeneformer('unused','unused','unused')


if __name__=='__main__':unittest.main()
