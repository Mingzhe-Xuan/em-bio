"""Retain original publisher encoders and all fixed native feature views."""
from pathlib import Path
import numpy as np
from emfm.evaluation.external_baselines.frozen import merged_gene_axis,native_state_row_formats

MODELS={
 'state600m':('models/state-se600m','configs/state-se600m-assets.json'),
 'state100m':('models/state-se100m','configs/state-se100m-assets.json'),
 'geneformer-v1':('models/geneformer-v1-10m','configs/geneformer-v1-10m-assets.json'),
 'geneformer-cancer104m':('models/geneformer-cancer104m','configs/geneformer-v2-104m-cancer-assets.json')}

EXTRA_MODELS={'geneformer-original316':('models/geneformer-v2-316m-external-v1',
                                      'configs/geneformer-v2-316m-native-assets.json')}


def resolve_model_spec(model,*,extra_model_profile=None,model_directory=None):
    if extra_model_profile is None:
        if model not in MODELS or model_directory is not None:
            raise ValueError('Default original four models do not accept a directory override')
        return MODELS[model]
    if extra_model_profile!='original316-v1' or model not in EXTRA_MODELS or model_directory is None:
        raise ValueError('Explicit original316 profile and model directory required')
    path=Path(model_directory)
    if not path.is_absolute() or '..' in path.parts or path.name!=Path(EXTRA_MODELS[model][0]).name:
        raise ValueError('Exact absolute persistent original316 model directory required')
    return str(path),EXTRA_MODELS[model][1]


def validated_views(views,model,rows):
    if model not in {*MODELS,*EXTRA_MODELS} or type(rows) is not int or rows<1:raise ValueError('Exact model and positive native rows required')
    if model.startswith('state'):
        width=2048 if model=='state600m' else 1024
        wanted={'cell':width,'dataset':10,'full':width+10}
    else:
        width={'geneformer-v1':256,'geneformer-cancer104m':768,'geneformer-original316':1152}[model]
        wanted={'mean-last':width,'mean-penultimate':width}
        if model!='geneformer-v1':wanted.update({'cls-last':width,'cls-penultimate':width})
        wanted['concatenated-native-views']=width*(len(wanted))
    if set(views)!=set(wanted):raise ValueError('Every original fixed native view required')
    result={}
    for name,width in wanted.items():
        value=np.asarray(views[name])
        if value.shape!=(rows,width) or not np.isfinite(value).all():raise ValueError('Complete finite full-width native axes required')
        result[name]=value.astype(np.float32)
    key='full' if model.startswith('state') else 'concatenated-native-views'
    expected=(np.concatenate([result['cell'],result['dataset']],axis=1) if model.startswith('state')
              else np.concatenate([result[k] for k in sorted(result) if k!=key],axis=1))
    if not np.array_equal(result[key],expected):raise ValueError('Fixed concatenation must preserve original exact view order')
    return result


class BiologicalNativeEncoder:
    def __init__(self,model,temporary_directory,code,*,state_panel_policy='publisher-default',
                 extra_model_profile=None,model_directory=None):
        directory,manifest=resolve_model_spec(model,extra_model_profile=extra_model_profile,model_directory=model_directory)
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise ValueError('Original family and exactly one allocated native GPU required')
        if state_panel_policy not in ['publisher-default','measured-panel-v1']:
            raise ValueError('Explicit supported optional State panel policy required')
        self.name=model;self.code=Path(code);self.state_panel_policy=state_panel_policy;self.model_directory=directory
        self.manifest=self.code/manifest;self.native_loader_gate=None
        if model.startswith('geneformer'):
            from emfm.models.pseudo_geneformer import NativePseudoGeneformer
            self.encoder=NativePseudoGeneformer(directory,self.manifest,temporary_directory,batch_size=4)
            self.loading=self.encoder.loading;self.install=self.encoder.installed
        else:
            from emfm.models.state_embedding import load_state_embedding
            from emfm.data.cellbench_embedding import load_symbol_dictionary
            self.encoder,self.loading=load_state_embedding(directory,
                'cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src',self.manifest)
            self.mapping,self.install=load_symbol_dictionary('cache/foundation-source-archives',self.code/'configs/geneformer-native-source.json')

    def _independent_geneformer_loader(self):
        from datasets import Dataset
        from geneformer import perturber_utils
        from geneformer.emb_extractor import get_embs
        gate=self.encoder.native_gate;tokenizer=self.encoder.tokenizer
        tokens=gate['input_ids'];data=Dataset.from_dict({'input_ids':tokens,'length':[len(r) for r in tokens]})
        oracle=perturber_utils.load_model('Pretrained',0,self.model_directory,mode='eval')
        inverse={v:k for k,v in tokenizer.gene_token_dict.items()};differences={}
        for offset in (0,-1):
            for mode in (('cell',) if self.encoder.version=='V1' else ('cell','cls')):
                values=get_embs(oracle,data,emb_mode=mode,layer_to_quant=oracle.config.num_hidden_layers+offset,
                    pad_token_id=tokenizer.gene_token_dict['<pad>'],forward_batch_size=1,
                    token_gene_dict=inverse,special_token=tokenizer.special_token,silent=True).detach().cpu().numpy()
                key=('mean' if mode=='cell' else 'cls')+('-last' if offset==0 else '-penultimate')
                np.testing.assert_allclose(gate['reference_views'][key],values,atol=1e-4,rtol=1e-4)
                differences[key]=float(np.max(np.abs(gate['reference_views'][key]-values)))
        self.native_loader_gate={'independent_author_loader_replay':True,'sample_ids':gate['sample_ids'],
            'same_tokens':True,'maximum_native_loader_difference':differences,
            'attention_implementation':oracle.config._attn_implementation}
        del oracle

    def encode(self,counts,gene_ids,sample_ids):
        import torch
        ids=list(sample_ids)
        if len(ids)!=counts.shape[0] or not ids or len(set(ids))!=len(ids):raise ValueError('Exact unique native sample rows required')
        raw,genes=merged_gene_axis(counts,gene_ids)
        np.random.seed(0);torch.manual_seed(0)
        if self.name.startswith('geneformer'):
            views,record=self.encoder.encode(raw,genes,ids)
            if self.native_loader_gate is None:self._independent_geneformer_loader()
            tokens={}
        else:
            import anndata,pandas as pd
            from state.emb.data import create_dataloader
            from emfm.data.independent_embedding import align_mixed_native_symbols
            from emfm.models.state_token_adaptation import native_token_embeddings
            aligned,vocabulary,coverage=align_mixed_native_symbols(raw,genes,self.mapping,self.encoder.protein_embeds)
            prepared,formats=native_state_row_formats(aligned)
            data=anndata.AnnData(prepared,obs=pd.DataFrame(index=ids),var=pd.DataFrame(index=vocabulary['symbols']))
            self.encoder._vci_conf.model.batch_size=8
            loader=create_dataloader(self.encoder._vci_conf,workers=1,adata=data,adata_name='biological-original',
                shape_dict={'biological-original':data.shape},shuffle=False,protein_embeds=self.encoder.protein_embeds,
                precision=torch.bfloat16,gene_column='gene_symbol')
            if self.state_panel_policy=='measured-panel-v1':
                from .state_panel import MeasuredPanelInferenceCollator
                loader.collate_fn=MeasuredPanelInferenceCollator(loader.collate_fn)
            values=[];token_ids=[];weights=[];masks=[];position=0
            for batch in loader:
                index=batch[3].numpy();np.testing.assert_array_equal(index,np.arange(position,position+len(index)))
                token_ids.append(batch[0].cpu().numpy().astype(np.int32));weights.append(batch[7].cpu().float().numpy())
                masks.append(batch[5].cpu().numpy().astype(bool))
                a,b=next(self.encoder.encode([batch]));values.append(np.concatenate([a,b],axis=1));position+=len(index)
            full=np.concatenate(values).astype(np.float32)
            tokens={'token_ids':np.concatenate(token_ids),'weights':np.concatenate(weights),'masks':np.concatenate(masks),
                    'sample_ids':np.asarray(ids),'protein_rows':np.asarray(self.loading['protein_rows'])}
            replay=[]
            with torch.no_grad():
                for start in range(0,len(ids),8):
                    r=slice(start,start+8)
                    replay.append(native_token_embeddings(self.encoder.model,torch.from_numpy(tokens['token_ids'][r]),
                        torch.from_numpy(tokens['weights'][r]),torch.from_numpy(tokens['masks'][r])).cpu().numpy())
            replay=np.concatenate(replay);np.testing.assert_allclose(full,replay,atol=1e-4,rtol=1e-4)
            width=full.shape[1]-10;views={'cell':full[:,:width],'dataset':full[:,width:],'full':full}
            record={'coverage':coverage,'native_count_formats':formats,'sample_ids':ids,
                    'state_panel_policy':self.state_panel_policy,'actual_sentence_length':tokens['token_ids'].shape[1],
                    'publisher_sentence_length':int(self.encoder._vci_conf.dataset.pad_length),
                    'captured_token_maximum_replay_difference':float(np.max(np.abs(full-replay)))}
            self.native_loader_gate={'native_inference_and_captured_token_replay':True}
        torch.cuda.synchronize()
        return validated_views(views,self.name,len(ids)),tokens,{**record,'native_loader_gate':self.native_loader_gate,
            'original_gene_columns':len(gene_ids),'merged_identical_gene_columns':len(genes),
            'original_counts_and_gene_ids_only':True,'evaluation_truth_loaded':False}
