"""Native, label-free Geneformer features for generated count mixtures."""
import hashlib
import json
from pathlib import Path
import pickle
import tempfile

import numpy as np


class NativePseudoGeneformer:
    def __init__(self,model_dir,asset_manifest,temporary_directory,*,batch_size=4):
        import torch
        import geneformer
        from emfm.data.geneformer_inputs import verify_native_install
        from .geneformer_embedding import load_native_geneformer
        if torch.cuda.device_count()!=1 or type(batch_size) is not int or batch_size<1:
            raise ValueError('One allocated CUDA GPU and positive native batch size required')
        self.directory=Path(temporary_directory)
        if not self.directory.is_dir() or self.directory.is_symlink():raise ValueError('Existing regular task temporary directory required')
        self.installed=verify_native_install(Path(geneformer.__file__).parent,'configs/geneformer-native-source.json')
        manifest=json.loads(Path(asset_manifest).read_text())
        if manifest['variant'] not in ('Geneformer-V1-10M','Geneformer-V2-104M_CLcancer'):
            raise ValueError('Exact supported original/cancer native model required')
        self.version='V1' if manifest['variant']=='Geneformer-V1-10M' else 'V2'
        self.tokenizer=geneformer.TranscriptomeTokenizer(custom_attr_name_dict={'sample_id':'sample_id','kind':'kind'},
            nproc=1,chunk_size=128,model_version=self.version)
        dictionary=geneformer.ENSEMBL_DICTIONARY_FILE_30M if self.version=='V1' else geneformer.ENSEMBL_DICTIONARY_FILE
        with open(dictionary,'rb') as f:self.mapping=pickle.load(f)
        if not isinstance(self.mapping,dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in self.mapping.items()):
            raise ValueError('Exact verified publisher symbol dictionary required')
        self.model,self.loading=load_native_geneformer(model_dir,asset_manifest)
        self.batch_size=batch_size;self.native_gate=None

    def encode(self,counts,gene_ids,sample_ids):
        import anndata
        import pandas as pd
        from emfm.data.geneformer_inputs import prepare_ensembl_counts
        from .geneformer_embedding import extract_native_geneformer
        from geneformer.emb_extractor import get_embs
        ids=list(sample_ids)
        if (len(ids)!=counts.shape[0] or not ids or len(set(ids))!=len(ids)
                or any(not isinstance(x,str) or not x.strip() for x in ids)):
            raise ValueError('Complete unique explicit pseudo sample IDs required')
        x,genes,totals,_,coverage=prepare_ensembl_counts(counts,gene_ids,self.mapping,
            self.tokenizer.gene_mapping_dict,self.tokenizer.gene_token_dict)
        obs=pd.DataFrame({'sample_id':ids,'kind':['pseudo']*len(ids),'n_counts':totals},index=ids)
        var=pd.DataFrame({'ensembl_id':genes},index=genes)
        with tempfile.TemporaryDirectory(prefix='pseudo-native-',dir=self.directory) as temporary:
            path=Path(temporary)/'input.h5ad';anndata.AnnData(x,obs=obs,var=var).write_h5ad(path)
            cells,metadata,counts_record=self.tokenizer.tokenize_anndata(path)
            if metadata.get('sample_id')!=ids or metadata.get('kind')!=['pseudo']*len(ids) or len(cells)!=len(ids):
                raise ValueError('Every generated row must survive native tokenization in exact order')
            data=self.tokenizer.create_dataset(cells,metadata,counts_record)
        if (data['sample_id']!=ids or set(data.column_names)!={'sample_id','kind','input_ids','length'}
                or any(n!=len(t) or n<1 or n>self.tokenizer.model_input_size for n,t in zip(data['length'],data['input_ids']))):
            raise ValueError('Complete label-free native token rows and lengths required')
        views=extract_native_geneformer(self.model,data,self.tokenizer,self.version,batch_size=self.batch_size,layer_offsets=(0,-1))
        if self.native_gate is None:
            query=data.select(list(range(min(2,len(data)))));differences={};reference={}
            inverse={v:k for k,v in self.tokenizer.gene_token_dict.items()}
            for offset in (0,-1):
                for mode in (('cell',) if self.version=='V1' else ('cell','cls')):
                    values=get_embs(self.model,query,emb_mode=mode,layer_to_quant=self.model.config.num_hidden_layers+offset,
                        pad_token_id=self.tokenizer.gene_token_dict['<pad>'],forward_batch_size=1,
                        token_gene_dict=inverse,special_token=self.tokenizer.special_token,silent=True).detach().cpu().numpy()
                    key=('mean' if mode=='cell' else 'cls')+('-last' if offset==0 else '-penultimate')
                    np.testing.assert_allclose(views[key][:len(query)],values,atol=1e-4,rtol=1e-4)
                    differences[key]=float(np.max(np.abs(views[key][:len(query)]-values)));reference[key]=values
            self.native_gate={'sample_ids':query['sample_id'],'input_ids':query['input_ids'],
                'maximum_author_extractor_difference':differences,'same_token_author_extractor_replay':True,
                'scope':'Author extractor on same retained model/tokens; independent measured-cache loader gate still required',
                'reference_views':reference}
        width=256 if self.version=='V1' else 768
        wanted={'mean-last','mean-penultimate'}|({'cls-last','cls-penultimate'} if self.version=='V2' else set())
        if set(views)!=wanted or any(v.shape!=(len(ids),width) or not np.isfinite(v).all() for v in views.values()):
            raise ValueError('All complete finite native pseudo feature views required')
        views['concatenated-native-views']=np.concatenate([views[k] for k in sorted(views)],axis=1)
        digest=hashlib.sha256()
        for row in data['input_ids']:digest.update(np.asarray(row,dtype='<i8').tobytes());digest.update(b';')
        return views,{'sample_ids':ids,'token_sha256':digest.hexdigest(),'coverage':coverage,'model_version':self.version}
