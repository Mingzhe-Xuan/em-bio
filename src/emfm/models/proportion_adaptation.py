"""Budgeted standard task adaptation; no query labels are used for training."""
import numpy as np
import torch
from torch import nn
from .state_token_adaptation import native_token_embeddings
from .deconvolution_baselines import fraction_mse


def project_simplex_torch(values):
    if values.ndim!=2 or values.shape[1]<1 or not torch.isfinite(values).all():raise ValueError('Finite readout score matrix required')
    ordered=torch.sort(values,dim=1,descending=True).values
    rank=torch.arange(1,values.shape[1]+1,device=values.device,dtype=values.dtype)
    shifted=ordered.cumsum(dim=1)-1
    active=(ordered-shifted/rank>0).sum(dim=1)
    threshold=shifted.gather(1,(active-1).unsqueeze(1))/active.unsqueeze(1)
    return torch.clamp_min(values-threshold,0)


class NativeFractionReadout(nn.Module):
    def __init__(self, encoder, ridge):
        super().__init__();self.encoder=encoder;device=encoder.pe_embedding.weight.device
        coefficients=torch.as_tensor(ridge['coefficients'],device=device,dtype=torch.float32)
        self.head=nn.Linear(coefficients.shape[0],coefficients.shape[1],device=device,dtype=torch.float32)
        with torch.no_grad():self.head.weight.copy_(coefficients.T);self.head.bias.copy_(torch.as_tensor(ridge['target_mean'],device=device,dtype=torch.float32))
        self.register_buffer('feature_mean',torch.as_tensor(ridge['feature_mean'],device=device,dtype=torch.float32))
        self.register_buffer('feature_scale',torch.as_tensor(ridge['feature_scale'],device=device,dtype=torch.float32))

    def raw_scores(self, ids, weights, masks):
        embedding=native_token_embeddings(self.encoder,ids,weights,masks)
        return self.head((embedding-self.feature_mean)/self.feature_scale)

    def forward(self, ids, weights, masks):
        return project_simplex_torch(self.raw_scores(ids,weights,masks))


def predict_fraction_readout(model, tokens, rows, batch_size, raw=False):
    model.eval();values=[];rows=np.asarray(rows,dtype=int)
    with torch.no_grad():
        for start in range(0,len(rows),batch_size):
            r=rows[start:start+batch_size]
            function=model.raw_scores if raw else model
            values.append(function(tokens['token_ids'][r],tokens['weights'][r],tokens['masks'][r]).cpu().numpy())
    return np.concatenate(values)


def train_fraction_readout(model, tokens, labels, groups, rows, plan, learning_rate, steps, seed, validation=None):
    rows=np.asarray(rows,dtype=int);labels=np.asarray(labels);groups=np.asarray(groups)
    if len(set(rows))!=len(rows) or len(rows)<2 or np.any(rows<0) or np.any(rows>=len(labels)):
        raise ValueError('Unique permitted training rows required')
    if validation is not None and set(rows)&set(validation):raise ValueError('Training and validation must be disjoint')
    if steps<0:raise ValueError('Nonnegative finite adaptation budget required')
    if steps==0:return []
    group_ids=np.unique(groups[rows]);prob=np.asarray([1/(len(group_ids)*np.sum(groups[rows]==groups[r])) for r in rows])
    rng=np.random.default_rng(seed);device=model.head.weight.device
    parameters=[p for p in model.encoder.parameters() if p.requires_grad]+list(model.head.parameters())
    optimizer=torch.optim.AdamW([{'params':[p for p in model.encoder.parameters() if p.requires_grad],'lr':learning_rate},
        {'params':model.head.parameters(),'lr':plan['head_learning_rate']}],weight_decay=plan['weight_decay'])
    trace=[]
    for step in range(1,steps+1):
        model.train();batch=rng.choice(rows,size=plan['batch_size'],replace=True,p=prob)
        optimizer.zero_grad(set_to_none=True)
        raw_objective=plan.get('training_objective')=='unprojected-mse'
        # Projected MSE can have zero gradient at an incorrect simplex vertex.
        function=model.raw_scores if raw_objective else model
        predicted=function(tokens['token_ids'][batch],tokens['weights'][batch],tokens['masks'][batch])
        truth=torch.as_tensor(labels[batch],device=device,dtype=torch.float32);loss=torch.mean((predicted-truth)**2)
        if not torch.isfinite(loss):raise FloatingPointError('Finite native adaptation loss required')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(parameters,plan['gradient_clip'])
        if not torch.isfinite(norm):raise FloatingPointError('Finite adaptation gradients required')
        optimizer.step()
        if step in plan['steps']:
            record={'steps':step,'adapter_learning_rate':float(learning_rate),'head_learning_rate':float(plan['head_learning_rate']),
                    'training_loss_last_batch':float(loss.detach().cpu()),'training_objective':plan.get('training_objective','projected-mse')}
            if raw_objective:
                raw_scores=predict_fraction_readout(model,tokens,rows,plan['batch_size'],raw=True)
                record['training_macro_raw_mse']=fraction_mse(raw_scores,labels[rows],groups[rows])
            if validation is not None:
                values=predict_fraction_readout(model,tokens,validation,plan['batch_size'])
                record['validation_macro_mse']=fraction_mse(values,labels[validation],groups[validation])
            trace.append(record)
    return trace
