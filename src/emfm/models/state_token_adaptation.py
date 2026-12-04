"""Differentiable native State encoding from captured, unchanged inference inputs."""
import torch


def native_token_embeddings(model, token_ids, weights, masks):
    if (token_ids.ndim!=2 or token_ids.shape!=weights.shape or token_ids.shape!=masks.shape
            or masks.dtype!=torch.bool or token_ids.dtype not in (torch.int32,torch.int64)
            or not len(token_ids) or torch.any(token_ids<0) or torch.any(token_ids>=model.pe_embedding.num_embeddings)
            or not torch.isfinite(weights).all() or torch.any(weights<0)):
        raise ValueError('Exact native token IDs, finite weights and masks required')
    device=model.pe_embedding.weight.device;size=len(token_ids)
    batch=(token_ids.to(device),torch.zeros((size,1),dtype=torch.long,device=device),None,
           torch.arange(size),None,masks,None,weights.to(device,dtype=model.pe_embedding.weight.dtype),None)
    context=torch.autocast(device_type='cuda',dtype=torch.bfloat16) if device.type=='cuda' else torch.autocast(device_type='cpu',enabled=False)
    with context:
        _,_,_,cell,dataset=model._compute_embedding_for_batch(batch)
        return torch.cat([cell,model.dataset_embedder(dataset)],dim=1).float()
