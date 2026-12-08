"""Optional inference-only State sentences for fully observed narrow panels."""


class MeasuredPanelInferenceCollator:
    """Retain native rank/log-weight rules, without unused decoder-loss sampling."""
    def __init__(self,native):
        if native.training:raise ValueError('This optional adapter is inference-only')
        self.native=native

    def __call__(self,batch):
        import torch
        native=self.native;cfg=native.cfg;sentences=[];weights=[];indices=[];datasets=[]
        for raw,index,dataset,dataset_number in batch:
            if raw.ndim!=2 or raw.shape[0]!=1 or not torch.isfinite(raw).all() or torch.any(raw<0):
                raise ValueError('One complete finite nonnegative measured panel row required')
            # Match the pinned native log/raw branch and measured feature mask.
            counts=torch.log1p(raw) if native.is_raw_integer_counts(raw) else raw.clone()
            mask=native.valid_gene_mask.get(dataset) if native.valid_gene_mask is not None else None
            global_ids=torch.as_tensor(native.dataset_to_protein_embeddings[dataset],dtype=torch.long)
            if mask is not None:
                mask=torch.as_tensor(mask,dtype=torch.bool)
                if len(global_ids)==len(mask):global_ids=global_ids[mask]
                if counts.shape[1]==len(mask):counts=counts[:,mask]
            if counts.shape[1]!=len(global_ids) or not len(global_ids) or counts.sum()<=0:
                raise ValueError('Exact positive measured panel and native protein row map required')
            n=len(global_ids);length=min(int(cfg.dataset.pad_length),n+1)
            cls=int(cfg.dataset.cls_token_idx)
            if length<2 or not 0<=cls<n:raise ValueError('Valid native CLS index and panel sequence required')
            perm=torch.randperm(n);rank=perm[torch.argsort(counts[0,perm],descending=True)]
            local=torch.cat([torch.tensor([cls]),rank[:length-1]])
            expression=counts/counts.sum(dim=1,keepdim=True)
            sentences.append(global_ids[local].to(torch.int32));weights.append((100*expression[0,local]))
            indices.append(index);datasets.append(dataset_number)
        if len({len(r) for r in sentences})!=1:raise ValueError('One common original feature panel per native batch required')
        ids=torch.stack(sentences);w=torch.stack(weights)
        if native.precision is not None:w=w.to(native.precision)
        # X is unused by the encoder forward; retain one valid native lookup for
        # the auxiliary return value, without inventing negative-gene targets.
        return (ids,torch.zeros((len(batch),1),dtype=torch.int32),None,
                torch.as_tensor(indices,dtype=torch.int32),None,torch.zeros_like(ids,dtype=torch.bool),None,w,
                torch.as_tensor(datasets,dtype=torch.int32) if native.use_dataset_info else None)
