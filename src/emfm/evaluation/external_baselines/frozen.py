"""Frozen native encoders and the unchanged author NNLS task readout."""
from pathlib import Path
import os,pickle,tempfile
import numpy as np
from scipy import sparse
from emfm.data.geneformer_inputs import prepare_ensembl_counts,verify_native_install
from emfm.data.cellbench_embedding import load_symbol_dictionary
from emfm.data.independent_embedding import align_mixed_native_symbols
from emfm.models.author_nnls import load_author_nnls,author_nnls_fractions

METHODS=('geneformer-v1-nnls','geneformer-cancer104m-nnls','state600m-nnls','state100m-nnls')
SOURCE_ROOT=Path(__file__).resolve().parents[4]


def merged_gene_axis(counts,genes):
    genes=np.asarray(genes,dtype=str);unique,index=np.unique(genes,return_inverse=True)
    x=sparse.csr_matrix(counts)
    if x.shape[1]!=len(genes):raise ValueError('Count/gene axis mismatch')
    transform=sparse.csr_matrix((np.ones(len(genes)),(np.arange(len(genes)),index)),shape=(len(genes),len(unique)))
    out=(x@transform).tocsr()
    np.testing.assert_array_equal(np.asarray(out.sum(axis=1)).ravel(),np.asarray(x.sum(axis=1)).ravel())
    return out,unique


def native_state_row_formats(raw):
    """Avoid the native log/raw heuristic ambiguity for very deep true pools."""
    from emfm.data.state_input import prepare_native_state_counts
    raw=sparse.csr_matrix(raw);depth=np.asarray(raw.sum(axis=1)).ravel();rows=[];formats=[]
    for i,total in enumerate(depth):
        row=raw[i]
        mode='log1p' if total<5_000_000 else 'raw'
        if mode=='raw' and row.max()<=35:raise ValueError('No unambiguous native representation for this deep pool')
        prepared,_=prepare_native_state_counts(row,mode);rows.append(prepared);formats.append(mode)
    return sparse.vstack(rows,format='csr'),formats


class FrozenNNLS:
    def __init__(self,method,archives):
        import torch
        if method not in METHODS or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise ValueError('Supported native model and exactly one Slurm GPU required')
        self.method=method;self.entry,self.author=load_author_nnls(archives,SOURCE_ROOT/'configs/deconversation-dwls-source-v1.json')
        if method.startswith('geneformer'):
            import geneformer
            from emfm.models.geneformer_embedding import load_native_geneformer
            self.geneformer=geneformer;self.version='V1' if method=='geneformer-v1-nnls' else 'V2'
            self.install=verify_native_install(Path(geneformer.__file__).parent,SOURCE_ROOT/'configs/geneformer-native-source.json')
            directory='models/geneformer-v1-10m' if self.version=='V1' else 'models/geneformer-cancer104m'
            manifest='configs/geneformer-v1-10m-assets.json' if self.version=='V1' else 'configs/geneformer-v2-104m-cancer-assets.json'
            self.model,self.loading=load_native_geneformer(directory,SOURCE_ROOT/manifest)
            self.tokenizer=geneformer.TranscriptomeTokenizer(custom_attr_name_dict={'sample_id':'sample_id'},nproc=1,chunk_size=128,model_version=self.version)
            dictionary=geneformer.ENSEMBL_DICTIONARY_FILE_30M if self.version=='V1' else geneformer.ENSEMBL_DICTIONARY_FILE
            with open(dictionary,'rb') as stream:self.mapping=pickle.load(stream)
        else:
            from emfm.models.state_embedding import load_state_embedding
            size='600m' if method=='state600m-nnls' else '100m'
            self.model,self.loading=load_state_embedding('models/state-se'+size,
                'cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src',SOURCE_ROOT/('configs/state-se'+size+'-assets.json'))
            self.mapping,self.install=load_symbol_dictionary(archives,SOURCE_ROOT/'configs/geneformer-native-source.json')

    def infer(self,x,profile,source,types,metadata):
        import torch,anndata,pandas as pd
        k=profile.shape[1]
        pools=[sparse.csr_matrix(source[types==j].sum(axis=0)) for j in range(k)]
        raw,genes=merged_gene_axis(sparse.vstack(pools+[sparse.csr_matrix(x)],format='csr'),metadata['gene_ids'])
        ids=['ref-'+str(j) for j in range(k)]+['query-'+str(j) for j in range(len(x))]
        np.random.seed(20261208);torch.manual_seed(20261208)
        if self.method.startswith('geneformer'):
            from emfm.models.geneformer_embedding import extract_native_geneformer
            prepared,features,totals,_,coverage=prepare_ensembl_counts(raw,genes,self.mapping,self.tokenizer.gene_mapping_dict,self.tokenizer.gene_token_dict)
            data=anndata.AnnData(prepared,obs=pd.DataFrame({'sample_id':ids,'n_counts':totals},index=ids),var=pd.DataFrame({'ensembl_id':features},index=features))
            with tempfile.TemporaryDirectory(prefix='external-native-gf-',dir=os.environ.get('TMPDIR')) as directory:
                path=Path(directory)/'counts.h5ad';data.write_h5ad(path)
                cells,attrs,counts=self.tokenizer.tokenize_anndata(path)
                tokens=self.tokenizer.create_dataset(cells,attrs,counts)
                if tokens['sample_id']!=ids:raise ValueError('Native tokenizer changed sample order')
                views=extract_native_geneformer(self.model,tokens,self.tokenizer,self.version,batch_size=4,layer_offsets=(0,))
                embeddings=views['mean-last']
        else:
            from state.emb.data import create_dataloader
            aligned,vocabulary,coverage=align_mixed_native_symbols(raw,genes,self.mapping,self.model.protein_embeds)
            encoder_counts,input_format=native_state_row_formats(aligned);coverage['native_count_formats']=input_format
            data=anndata.AnnData(encoder_counts,obs=pd.DataFrame(index=ids),var=pd.DataFrame(index=vocabulary['symbols']))
            self.model._vci_conf.model.batch_size=8
            loader=create_dataloader(self.model._vci_conf,workers=1,adata=data,adata_name='external-fixed-panel',
                shape_dict={'external-fixed-panel':data.shape},shuffle=False,protein_embeds=self.model.protein_embeds,
                precision=torch.bfloat16,gene_column='gene_symbol')
            blocks=[];position=0
            for batch in loader:
                idx=batch[3].numpy()
                if not np.array_equal(idx,np.arange(position,position+len(idx))):raise ValueError('Native encoder sample order mismatch')
                a,b=next(self.model.encode([batch]));blocks.append(np.concatenate([a,b],axis=1));position+=len(idx)
            embeddings=np.concatenate(blocks).astype(np.float32)
        torch.cuda.synchronize()
        q=author_nnls_fractions(self.entry,embeddings[:k].T,embeddings[k:],[str(j) for j in range(k)],ids[k:])
        return q,np.ones(len(x),bool),{'author_readout':self.author,'native_loading':self.loading,'native_install':self.install,
            'coverage':coverage,'embedding_width':embeddings.shape[1],'pooled_source_reference':True,
            'native_view':'Geneformer mean-last or State native concatenated main/dataset embeddings',
            'scope':'Frozen author-normalized NNLS readout; separate from train-selected kernel or supervised adaptation baseline'}
