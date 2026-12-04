"""Standard low-rank adaptation control; frozen native weights remain untouched."""
import math
import re
import torch
from torch import nn
from torch.nn import functional as F


class LowRankLinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(base,nn.Linear) or rank<1 or rank>min(base.in_features,base.out_features) or not math.isfinite(alpha) or alpha<=0:
            raise ValueError('A native Linear, valid rank and positive alpha are required')
        self.base=base;self.base.requires_grad_(False);self.rank=rank;self.alpha=float(alpha)
        self.lora_A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.lora_B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))

    def forward(self,x):
        native=self.base(x)
        residual=F.linear(F.linear(x.float(),self.lora_A),self.lora_B)*(self.alpha/self.rank)
        return native+residual.to(native.dtype)


def install_state_lowrank(model, rank=8, alpha=8):
    if any(isinstance(m,LowRankLinear) for m in model.modules()):raise ValueError('Adapters are already installed')
    pattern=r'(encoder\.0|transformer_encoder\.layers\.\d+\.(qkv_proj|out_proj|linear1|linear2)|decoder\.0\.(intermediate_dense|dense)|decoder\.1)'
    candidates=[(name,m) for name,m in model.named_modules() if re.fullmatch(pattern,name)]
    if not candidates or not any(name.startswith('transformer_encoder.layers.') for name,_ in candidates):
        raise ValueError('The pinned native State Linear layout is required')
    # Validate all targets before changing any module.
    if any(not isinstance(m,nn.Linear) or rank>min(m.in_features,m.out_features) for _,m in candidates):
        raise ValueError('All selected native targets must support the declared rank')
    model.requires_grad_(False)
    for name,base in candidates:
        parent_name,_,child=name.rpartition('.');parent=model.get_submodule(parent_name)
        setattr(parent,child,LowRankLinear(base,rank,alpha))
    return [{'module':name,'in_features':m.in_features,'out_features':m.out_features,'rank':rank,'alpha':float(alpha)} for name,m in candidates]


def adapter_record(model):
    targets=[{'module':n,'in_features':m.base.in_features,'out_features':m.base.out_features,'rank':m.rank,'alpha':m.alpha}
             for n,m in model.named_modules() if isinstance(m,LowRankLinear)]
    if not targets:raise ValueError('Installed native adapters required')
    weights={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n.endswith(('.lora_A','.lora_B'))}
    return {'schema_version':1,'targets':targets,'weights':weights}


def restore_adapters(model, record):
    current=adapter_record(model)
    if record.get('schema_version')!=1 or record['targets']!=current['targets'] or set(record['weights'])!=set(current['weights']):
        raise ValueError('Exact adapter target manifest and complete tensor names required')
    params=dict(model.named_parameters())
    for name,value in record['weights'].items():
        if not isinstance(value,torch.Tensor) or value.shape!=params[name].shape or value.dtype!=torch.float32 or not torch.isfinite(value).all():
            raise ValueError('Exact finite FP32 adapter checkpoint tensors required')
    with torch.no_grad():
        for name,value in record['weights'].items():params[name].copy_(value.to(params[name].device))


def frozen_parameter_versions(model):
    return {n:(id(p),p._version) for n,p in model.named_parameters() if not p.requires_grad}
