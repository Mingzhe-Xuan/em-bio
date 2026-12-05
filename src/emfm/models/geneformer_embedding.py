"""Strict publisher tensors and unmodified native Geneformer embedding extraction."""
import json
from pathlib import Path


def native_variant_shape(variant):
    shapes={'Geneformer-V1-10M':('V1',(6,256,2048,25426)),
            'Geneformer-V2-104M_CLcancer':('V2',(12,768,4096,20275)),
            'Geneformer-V2-316M':('V2',(18,1152,4096,20275))}
    if variant not in shapes:raise ValueError('Exact supported pinned publisher variant required')
    return shapes[variant]


def strict_load_publisher_tensors(model, weights):
    import torch
    preserved=[]
    for name in ('bert.embeddings.position_ids','bert.embeddings.token_type_ids'):
        if name not in weights or name in model.state_dict():continue
        parent_name,attribute=name.rsplit('.',1);parent=model.get_submodule(parent_name)
        expected=getattr(parent,attribute,None)
        if (expected is None or weights[name].dtype!=expected.dtype or weights[name].shape!=expected.shape
                or not torch.equal(weights[name].cpu(),expected.cpu())):
            raise ValueError('Publisher position/type buffer must exactly match the native architecture')
        parent.register_buffer(attribute,expected,persistent=True);preserved.append(name)
    expected=model.state_dict()
    if set(weights)-set(expected):raise ValueError('Unexpected publisher tensors must not be omitted')
    groups={}
    for name,value in expected.items():
        key=(value.untyped_storage().data_ptr(),value.storage_offset(),tuple(value.shape),tuple(value.stride()),value.dtype)
        groups.setdefault(key,[]).append(name)
    expanded=dict(weights);aliases={}
    for group in groups.values():
        available=[name for name in group if name in weights]
        if not available:raise ValueError('Missing independent publisher tensor; only actual tied aliases may be restored')
        base=weights[available[0]]
        for name in available:
            if (weights[name].shape!=expected[name].shape or weights[name].dtype!=expected[name].dtype
                    or not torch.isfinite(weights[name]).all() or not torch.equal(weights[name],base)):
                raise ValueError('Publisher tensors must be finite, shape/dtype exact and tied aliases consistent')
        for name in group:
            if name not in expanded:expanded[name]=base;aliases[name]=available[0]
    model.load_state_dict(expanded,strict=True)
    actual=model.state_dict()
    for name,value in weights.items():
        if not torch.equal(actual[name].cpu(),value.cpu()):raise RuntimeError('Published tensor was not retained exactly')
    model.requires_grad_(False);model.eval()
    return {'strict_state_dict_loaded':True,'serialized_tensors':len(weights),'native_state_tensors':len(actual),
            'restored_actual_tied_aliases':aliases,'preserved_publisher_buffers':preserved,
            'all_serialized_tensors_retained_exactly':True}


def load_native_geneformer(model_directory, asset_manifest, device='cuda'):
    from transformers import BertConfig,BertForMaskedLM
    from safetensors.torch import load_file
    from emfm.data.download import sha256_file
    directory=Path(model_directory);manifest=json.loads(Path(asset_manifest).read_text());checked={}
    if (manifest['repository']!='ctheodoris/Geneformer'
            or manifest['revision']!='1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5'
            or manifest['variant'] not in ('Geneformer-V1-10M','Geneformer-V2-104M_CLcancer','Geneformer-V2-316M')):
        raise ValueError('Exact pinned supported Geneformer publisher assets required')
    for row in manifest['assets']:
        if Path(row['filename']).name!=row['filename'] or row['filename'] in checked:raise ValueError('Unique safe asset names required')
        p=directory/row['filename']
        if p.is_symlink() or p.stat().st_size!=row['size'] or sha256_file(p)!=row['sha256']:
            raise ValueError('Complete publisher asset integrity required before model loading')
        checked[row['filename']]=row['sha256']
    if not {'model.safetensors','config.json'}<=set(checked):raise ValueError('Complete publisher architecture and weights required')
    config=BertConfig.from_json_file(str(directory/'config.json'));config.output_hidden_states=True;config.output_attentions=False
    shape=(config.num_hidden_layers,config.hidden_size,config.max_position_embeddings,config.vocab_size)
    _,wanted=native_variant_shape(manifest['variant'])
    if config.architectures!=['BertForMaskedLM'] or shape!=wanted:raise ValueError('Exact publisher native architecture required')
    model=BertForMaskedLM(config);weights=load_file(str(directory/'model.safetensors'),device='cpu')
    record=strict_load_publisher_tensors(model,weights);del weights
    model.to(device)
    return model,{**record,'repository':manifest['repository'],'revision':manifest['revision'],'variant':manifest['variant'],
                  'publisher_assets':checked,'last_hidden_layer':config.num_hidden_layers,'device':str(device),'dtype':'float32'}


class _SingleNativeBatch:
    def __init__(self,model):
        self.model=model;self.config=model.config;self.inputs=None;self.output=None;self.forward_count=0

    def __call__(self,**kwargs):
        import torch
        if self.output is None:
            self.inputs={k:v.detach().clone() for k,v in kwargs.items()}
            self.output=self.model.bert(**kwargs);self.forward_count+=1
        elif set(kwargs)!=set(self.inputs) or any(not torch.equal(v,self.inputs[k]) for k,v in kwargs.items()):
            raise ValueError('Native views must use exactly the same batch inputs before forward reuse')
        return self.output


def extract_native_geneformer(model,dataset,tokenizer,model_version,batch_size=4,layer_offsets=(0,)):
    import numpy as np
    from geneformer.emb_extractor import get_embs
    if (model_version not in ('V1','V2') or batch_size<1 or len(dataset)<1 or model.training
            or not layer_offsets or len(set(layer_offsets))!=len(layer_offsets)
            or any(type(i) is not int or i not in (0,-1) or model.config.num_hidden_layers+i<1 for i in layer_offsets)):
        raise ValueError('Native evaluation mode, valid layers, nonempty data and positive batch size required')
    expected_size=2048 if model_version=='V1' else 4096
    if model.config.max_position_embeddings!=expected_size or tokenizer.model_input_size!=expected_size:
        raise ValueError('Model and tokenizer versions must match')
    inverse={v:k for k,v in tokenizer.gene_token_dict.items()}
    modes=('cell',) if model_version=='V1' else ('cell','cls');arrays={}
    for start in range(0,len(dataset),batch_size):
        rows=list(range(start,min(start+batch_size,len(dataset))));batch=dataset.select(rows);cached=_SingleNativeBatch(model)
        for offset in layer_offsets:
            for mode in modes:
                values=get_embs(cached,batch,emb_mode=mode,layer_to_quant=model.config.num_hidden_layers+offset,
                    pad_token_id=tokenizer.gene_token_dict['<pad>'],forward_batch_size=batch_size,token_gene_dict=inverse,
                    special_token=tokenizer.special_token,silent=True).detach().cpu().numpy().astype(np.float32)
                if values.shape!=(len(batch),model.config.hidden_size) or not np.isfinite(values).all():
                    raise ValueError('Complete finite native gene-mean/CLS output required')
                name=('mean' if mode=='cell' else 'cls')+('-last' if offset==0 else '-penultimate')
                arrays.setdefault(name,[]).append(values)
        if cached.forward_count!=1:raise ValueError('Exactly one native encoder forward per actual batch required')
    return {name:np.concatenate(values) for name,values in arrays.items()}
