"""Two-step GPU integration only: native inputs, adapter gradients and strict replay."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
    p.add_argument('--representation-cache',type=Path,required=True);p.add_argument('--dataset',choices=('cellbench','gse220605'),required=True)
    p.add_argument('--model-dir',type=Path,default=Path('models/state-se100m'));p.add_argument('--asset-manifest',type=Path,default=Path('configs/state-se100m-assets.json'))
    p.add_argument('--state-source',type=Path,default=Path('cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src'));args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Native task adaptation integration requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    import numpy as np
    import torch
    from emfm.data.download import sha256_file
    from emfm.models.state_embedding import load_state_embedding
    from emfm.models.lowrank_adaptation import install_state_lowrank,adapter_record,restore_adapters,frozen_parameter_versions
    from emfm.models.state_token_adaptation import native_token_embeddings
    if torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated CUDA GPU required')
    started=perf_counter()
    if args.dataset=='cellbench':
        from emfm.data.cellbench_task import load_cellbench_cache,split_cellbench_records
        from emfm.data.cellbench_embedding import load_representation_cache
        protocol=Path('configs/cellbench-counts-pilot-v1.json');plan=json.loads(protocol.read_text());data,_,_=load_cellbench_cache(plan['cache_directory'],plan['cache_config_sha256'])
        ids=[tech+':'+r['cell_id'] for tech in plan['platforms'] for r in data[tech]['records']]
        arrays,_,rep_config,rep_done=load_representation_cache(args.representation_cache,sha256_file(protocol),ids)
        tech=plan['platforms'][0];item=data[tech];fold=split_cellbench_records(item['records'],item['fractions'],plan['held_amounts_pg'][0],plan['split'])
        train=np.concatenate([fold['roles']['reference'],fold['roles']['final_calibration']]);labels=fold['nominal_fractions']
    else:
        from emfm.data.independent_task import load_independent_cache
        from emfm.data.independent_embedding import load_independent_representation
        protocol=Path('configs/independent-cellmix-v1.json');plan=json.loads(protocol.read_text());data,folds,_=load_independent_cache(plan)
        arrays,_,rep_config,rep_done=load_independent_representation(args.representation_cache,sha256_file(protocol),data['sample_ids'])
        fold=folds[plan['mixtures'][0]];train=np.concatenate([fold['reference'],fold['training_mixture']]);labels=data['labels']
    if not rep_config.get('save_native_inputs') or Path(rep_config['model_dir']).name!=args.model_dir.name:
        raise ValueError('Captured inputs from the identical native model are required')
    input_path=args.representation_cache/'native_inputs.npz';asset=rep_done['artifacts']['native_inputs.npz']
    if input_path.stat().st_size!=asset['size'] or sha256_file(input_path)!=asset['sha256']:raise ValueError('Native input artifact integrity failed')
    with np.load(input_path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['cell_ids'],arrays['cell_ids'])
        token_ids=torch.from_numpy(z['token_ids'].astype(np.int64));weights=torch.from_numpy(z['weights']);masks=torch.from_numpy(z['masks'])
    output=Path('runs/native-adaptation-smoke')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'dataset':args.dataset,
            'protocol_sha256':sha256_file(protocol),'representation_config_sha256':rep_done['config_sha256'],
            'scope':'integration-smoke-only','steps':2,'training_rows':train.tolist(),'outer_queries_used':False}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    torch.manual_seed(0);torch.cuda.reset_peak_memory_stats();inferer,loading=load_state_embedding(args.model_dir,args.state_source,args.asset_manifest)
    model=inferer.model;probe=train[:min(8,len(train))]
    with torch.no_grad():base=native_token_embeddings(model,token_ids[probe],weights[probe],masks[probe])
    difference=float(np.max(np.abs(base.cpu().numpy()-arrays['embeddings'][probe])))
    if difference>1e-4:raise ValueError('Differentiable native replay disagrees with original inputs/encoding')
    targets=install_state_lowrank(model,8,8);initial=adapter_record(model);versions=frozen_parameter_versions(model)
    width=arrays['embeddings'].shape[1];head=torch.nn.Linear(width,labels.shape[1],device='cuda',dtype=torch.float32)
    mean=torch.tensor(arrays['embeddings'][train].mean(axis=0),device='cuda');scale=torch.tensor(arrays['embeddings'][train].std(axis=0),device='cuda').clamp_min(1e-4)
    optimizer=torch.optim.AdamW([{'params':[p for p in model.parameters() if p.requires_grad],'lr':1e-3},{'params':head.parameters(),'lr':1e-2}],weight_decay=1e-4)
    losses=[]
    for step in range(2):
        optimizer.zero_grad(set_to_none=True);embedding=native_token_embeddings(model,token_ids[probe],weights[probe],masks[probe])
        prediction=torch.softmax(head((embedding-mean)/scale),dim=1);truth=torch.tensor(labels[probe],device='cuda',dtype=torch.float32)
        loss=torch.mean((prediction-truth)**2)
        if not torch.isfinite(loss):raise FloatingPointError('Finite native adaptation loss required')
        loss.backward();gradient_norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad]+list(head.parameters()),1.)
        if not torch.isfinite(gradient_norm):raise FloatingPointError('Finite native adaptation gradients required')
        optimizer.step();losses.append(float(loss.detach().cpu()))
    if frozen_parameter_versions(model)!=versions or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError('Frozen native base weights changed or received gradients')
    final_adapters=adapter_record(model)
    changed=sum(not torch.equal(value,initial['weights'][name]) for name,value in final_adapters['weights'].items())
    if changed==0:raise RuntimeError('Native integration must actually update an adapter tensor')
    with torch.no_grad():before=torch.softmax(head((native_token_embeddings(model,token_ids[probe],weights[probe],masks[probe])-mean)/scale),dim=1).cpu()
    record={'adapters':final_adapters,'head':{k:v.detach().cpu() for k,v in head.state_dict().items()},'mean':mean.cpu(),'scale':scale.cpu()}
    torch.save(record,output/'adaptation.pt');restore_adapters(model,initial)
    saved=torch.load(output/'adaptation.pt',map_location='cpu',weights_only=True);restore_adapters(model,saved['adapters']);head.load_state_dict(saved['head'],strict=True)
    with torch.no_grad():after=torch.softmax(head((native_token_embeddings(model,token_ids[probe],weights[probe],masks[probe])-mean)/scale),dim=1).cpu()
    torch.testing.assert_close(before,after,atol=1e-5,rtol=1e-5)
    done={**config,'config_sha256':sha256_file(output/'config.json'),'native_replay_max_difference':difference,
          'target_modules':targets,'trainable_adapter_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
          'losses_integration_only':losses,'changed_adapter_tensors':changed,'frozen_base_versions_unchanged':True,'checkpoint_replay_verified':True,
          'checkpoint':{'size':(output/'adaptation.pt').stat().st_size,'sha256':sha256_file(output/'adaptation.pt')},
          'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'seconds':perf_counter()-started,'loading':loading}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
