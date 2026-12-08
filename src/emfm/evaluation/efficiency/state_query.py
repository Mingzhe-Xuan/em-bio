"""Fresh original State tokenization context without re-encoding source batches."""
import numpy as np


def check_context(indices,query,live,cold):
    indices,query=np.asarray(indices),np.asarray(query)
    if (indices.ndim!=1 or query.ndim!=1 or not len(indices) or not len(query)
            or indices.dtype.kind not in 'iu' or query.dtype.kind not in 'iu' or indices.min()<0
            or indices.max()>=len(cold['token_ids'])
            or len(set(indices.tolist()))!=len(indices) or len(set(query.tolist()))!=len(query)
            or not set(query.tolist())<=set(indices.tolist())):
        raise ValueError('Complete original native query batch identities required')
    for name in ['token_ids','weights','masks']:
        np.testing.assert_array_equal(live[name],np.asarray(cold[name])[indices])
    return np.asarray([indices.tolist().index(int(q)) for q in query],dtype=int)


def original_query_contexts(encoder,counts,task,cold):
    from time import perf_counter
    started=perf_counter()
    import torch,anndata,pandas as pd
    from state.emb.data import create_dataloader
    from emfm.evaluation.external_baselines.frozen import merged_gene_axis,native_state_row_formats
    from emfm.data.independent_embedding import align_mixed_native_symbols
    from emfm.models.biological_fm.state_panel import MeasuredPanelInferenceCollator
    if not encoder.name.startswith('state') or encoder.state_panel_policy!='measured-panel-v1':
        raise ValueError('Explicit original biological measured-panel State required')
    raw,genes=merged_gene_axis(counts,task['gene_ids']);np.random.seed(0);torch.manual_seed(0)
    aligned,vocabulary,coverage=align_mixed_native_symbols(raw,genes,encoder.mapping,encoder.encoder.protein_embeds)
    prepared,formats=native_state_row_formats(aligned);ids=task['sample_ids'].tolist()
    data=anndata.AnnData(prepared,obs=pd.DataFrame(index=ids),var=pd.DataFrame(index=vocabulary['symbols']))
    encoder.encoder._vci_conf.model.batch_size=8
    loader=create_dataloader(encoder.encoder._vci_conf,workers=1,adata=data,adata_name='biological-original',
        shape_dict={'biological-original':data.shape},shuffle=False,protein_embeds=encoder.encoder.protein_embeds,
        precision=torch.bfloat16,gene_column='gene_symbol')
    loader.collate_fn=MeasuredPanelInferenceCollator(loader.collate_fn)
    contexts=[];position=0;seen=[]
    for batch in loader:
        indices=batch[3].numpy();np.testing.assert_array_equal(indices,np.arange(position,position+len(indices)));position+=len(indices)
        queries=np.asarray([i for i in task['evaluation'] if i in indices],int)
        if not len(queries):continue
        live={'token_ids':batch[0].cpu().numpy().astype(np.int32),'weights':batch[7].cpu().float().numpy(),
              'masks':batch[5].cpu().numpy().astype(bool)}
        local=check_context(indices,queries,live,cold)
        contexts.append({'batch':batch,'tokens':{k:torch.from_numpy(v) for k,v in live.items()},'query_local':local,'query_global':queries})
        seen.extend(queries.tolist())
    if position!=len(ids) or seen!=task['evaluation'].tolist():raise ValueError('Entire original tokenization and all query identities required')
    return contexts,{'mode':'original-tokenizer-context','all_original_rows_freshly_tokenized':position,
        'GPU_forward_on_source_only_batches':False,'query_tokens_fresh_and_exactly_replayed':True,
        'cached_tokens_used_for_forward':False,'native_query_batch_sizes':[len(c['batch'][3]) for c in contexts],
        'whole_fold_tokenization_and_identity_check_wall_seconds':perf_counter()-started,
        'native_gene_coverage':coverage,'native_count_formats':formats}


def frozen_views(encoder,contexts):
    values=[]
    for context in contexts:
        cell,dataset=next(encoder.encoder.encode([context['batch']]))
        values.append(np.concatenate([cell,dataset],axis=1)[context['query_local']])
    full=np.concatenate(values).astype(np.float32);width=full.shape[1]-10
    return {'cell':full[:,:width],'dataset':full[:,width:],'full':full}


def adapted_prediction(head,contexts,batch_size):
    from emfm.models.proportion_adaptation import predict_fraction_readout
    return np.concatenate([predict_fraction_readout(head,c['tokens'],c['query_local'],batch_size) for c in contexts])
