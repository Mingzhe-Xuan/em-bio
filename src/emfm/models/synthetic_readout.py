"""Standard supervised MLP paths for generated read-contribution labels."""
import numpy as np


def _network(features,components,width,device):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(features,width),torch.nn.GELU(),
        torch.nn.Linear(width,components)).to(device=device,dtype=torch.float32)


def fit_synthetic_heads(features,read_fractions,spec,*,device='cpu'):
    import torch
    x=np.asarray(features,dtype=float);q=np.asarray(read_fractions,dtype=float)
    widths=spec['hidden_widths'];steps=spec['steps'];rates=spec['learning_rates']
    if (x.ndim!=2 or x.shape[1]<1 or len(x)<2 or q.ndim!=2 or q.shape[0]!=len(x) or q.shape[1]<2
            or not np.isfinite(x).all() or not np.isfinite(q).all() or np.any(q<0)
            or not np.allclose(q.sum(axis=1),1,atol=1e-8,rtol=0)
            or not widths or any(type(w) is not int or w<1 for w in widths) or len(set(widths))!=len(widths)
            or not steps or sorted(set(steps))!=steps or any(type(s) is not int or s<1 for s in steps)
            or not rates or any(not np.isfinite(r) or r<=0 for r in rates)
            or type(spec['seed']) is not int or spec['seed']<0
            or type(spec['batch_size']) is not int or spec['batch_size']<1
            or not np.isfinite(spec['weight_decay']) or spec['weight_decay']<0
            or not np.isfinite(spec['gradient_clip']) or spec['gradient_clip']<=0):
        raise ValueError('Finite training features/simplex labels and explicit positive head budget required')
    mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale==0]=1
    values=torch.as_tensor((x-mean)/scale,device=device,dtype=torch.float32)
    targets=torch.as_tensor(q,device=device,dtype=torch.float32);models=[]
    for width in widths:
        for rate in rates:
            torch.manual_seed(spec['seed']);rng=np.random.default_rng(spec['seed'])
            network=_network(x.shape[1],q.shape[1],width,device)
            optimizer=torch.optim.AdamW(network.parameters(),lr=rate,weight_decay=spec['weight_decay'])
            for step in range(1,max(steps)+1):
                rows=rng.integers(0,len(x),size=spec['batch_size']);optimizer.zero_grad(set_to_none=True)
                predicted=torch.softmax(network(values[rows]),dim=1);loss=torch.mean((predicted-targets[rows])**2)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite synthetic-head loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(network.parameters(),spec['gradient_clip'])
                if not torch.isfinite(norm):raise FloatingPointError('Nonfinite synthetic-head gradients')
                optimizer.step()
                if step in steps:
                    network.eval()
                    with torch.no_grad():mse=float(torch.mean((torch.softmax(network(values),dim=1)-targets)**2).cpu())
                    record={'feature_mean':mean.copy(),'feature_scale':scale.copy(),'width':int(width),
                        'components':int(q.shape[1]),'steps':step,'learning_rate':float(rate),'training_read_fraction_mse':mse}
                    record.update({key:value.detach().cpu().numpy().copy() for key,value in network.state_dict().items()})
                    models.append(record);network.train()
    return models


def predict_synthetic_head(features,record,*,device='cpu',batch_size=128):
    import torch
    x=np.asarray(features,dtype=float);mean=np.asarray(record['feature_mean']);scale=np.asarray(record['feature_scale'])
    width=int(np.asarray(record['width']).item());components=int(np.asarray(record['components']).item())
    if (x.ndim!=2 or not len(x) or mean.ndim!=1 or x.shape[1]!=len(mean) or scale.shape!=mean.shape
            or not np.isfinite(x).all() or not np.isfinite(mean).all() or not np.isfinite(scale).all()
            or np.any(scale<=0) or width<1 or components<2 or type(batch_size) is not int or batch_size<1):
        raise ValueError('Finite aligned features and exact saved normalization/architecture required')
    model=_network(x.shape[1],components,width,device);expected=model.state_dict();state={}
    for key,tensor in expected.items():
        value=np.asarray(record[key])
        if value.shape!=tuple(tensor.shape) or not np.isfinite(value).all():raise ValueError('Complete finite saved MLP weights required')
        state[key]=torch.as_tensor(value.copy(),device=device,dtype=torch.float32)
    model.load_state_dict(state,strict=True);model.eval();predictions=[]
    with torch.no_grad():
        for start in range(0,len(x),batch_size):
            values=torch.as_tensor((x[start:start+batch_size]-mean)/scale,device=device,dtype=torch.float32)
            predictions.append(torch.softmax(model(values),dim=1).cpu().numpy())
    result=np.asarray(np.concatenate(predictions),dtype=float)
    if not np.isfinite(result).all():raise FloatingPointError('Nonfinite synthetic-head prediction')
    result/=result.sum(axis=1,keepdims=True)
    return result
