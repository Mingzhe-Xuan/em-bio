"""Finite-budget native State adaptation on the unchanged real proportion tasks."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
    p.add_argument('--dataset',choices=('cellbench','gse220605'),required=True);p.add_argument('--representation-cache',type=Path,required=True)
    p.add_argument('--integration-dir',type=Path,required=True);p.add_argument('--protocol',type=Path,default=Path('configs/native-proportion-adaptation-v1.json'))
    p.add_argument('--inner-only',action='store_true',help='Optimization diagnostic: no fitted query prediction or outer metrics')
    p.add_argument('--first-fold-only',action='store_true',help='Use the first fixed fold for an inner-only integration diagnostic')
    p.add_argument('--model-dir',type=Path,default=Path('models/state-se100m'));p.add_argument('--asset-manifest',type=Path,default=Path('configs/state-se100m-assets.json'))
    p.add_argument('--state-source',type=Path,default=Path('cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src'));args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real native task adaptation requires Slurm')
    if args.first_fold_only and not args.inner_only:p.error('--first-fold-only is restricted to --inner-only diagnostics')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    import numpy as np
    import torch
    from emfm.data.download import sha256_file
    from emfm.data.native_adaptation import load_native_adaptation_task
    from emfm.models.state_embedding import load_state_embedding
    from emfm.models.lowrank_adaptation import install_state_lowrank,adapter_record,restore_adapters,frozen_parameter_versions
    from emfm.models.state_token_adaptation import native_token_embeddings
    from emfm.models.proportion_adaptation import NativeFractionReadout,predict_fraction_readout,train_fraction_readout
    from emfm.models.deconvolution_baselines import fit_ridge_path,predict_ridge,fraction_mse
    if torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated CUDA GPU required')
    started=perf_counter();plan=json.loads(args.protocol.read_text());task=load_native_adaptation_task(args.dataset,args.representation_cache)
    if (plan['schema_version']!=1 or args.dataset not in plan['datasets'] or args.model_dir.name not in plan['models']
            or not plan['include_zero_step'] or not plan['steps'] or sorted(set(plan['steps']))!=plan['steps']
            or min(plan['steps'])<1 or max(plan['steps'])>100 or plan['rank']!=8
            or Path(task['cache_config']['model_dir']).name!=args.model_dir.name):raise ValueError('Exact frozen task/model/adaptation budget required')
    integration=json.loads((args.integration_dir/'completed.json').read_text());integration_config=json.loads((args.integration_dir/'config.json').read_text())
    status=json.loads(Path('logs/job-'+integration['job_id']+'-status.json').read_text())
    if (status['exit_code']!=0 or status['source_commit']!=integration['commit'] or integration_config['commit']!=integration['commit']
            or sha256_file(args.integration_dir/'config.json')!=integration['config_sha256'] or integration['scope']!='integration-smoke-only'
            or integration['representation_config_sha256']!=task['cache_done']['config_sha256']
            or not integration['checkpoint_replay_verified'] or not integration['frozen_base_versions_unchanged']):
        raise ValueError('Successful native integration on the exact captured input cache required')
    output=Path('runs/native-adaptation-inner' if args.inner_only else 'runs/native-adaptation')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'dataset':args.dataset,
        'model_dir':str(args.model_dir),'protocol':plan,'protocol_sha256':sha256_file(args.protocol),
        'source_protocol_sha256':task['source_protocol_sha256'],'representation_config_sha256':task['cache_done']['config_sha256'],
        'integration_config_sha256':integration['config_sha256'],'inner_only':args.inner_only,'first_fold_only':args.first_fold_only,
        'scope':'inner-optimization-diagnostic' if args.inner_only else plan['scope']}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    torch.manual_seed(plan['seed']);torch.cuda.reset_peak_memory_stats();inferer,loading=load_state_embedding(args.model_dir,args.state_source,args.asset_manifest)
    model=inferer.model;tokens={k:torch.from_numpy(task['tokens'][k]) for k in ('token_ids','weights','masks')}
    if int(task['tokens']['protein_rows'])!=loading['protein_rows']:raise ValueError('Native token table and pretrained model differ')
    base=[]
    with torch.no_grad():
        for start in range(0,len(task['sample_ids']),plan['batch_size']):
            r=slice(start,start+plan['batch_size']);base.append(native_token_embeddings(model,tokens['token_ids'][r],tokens['weights'][r],tokens['masks'][r]).cpu().numpy())
    features=np.concatenate(base);difference=float(np.max(np.abs(features-task['arrays']['embeddings'])))
    if difference>1e-4:raise ValueError('Native captured-token encoding must reproduce the original frozen baseline')
    target_modules=install_state_lowrank(model,plan['rank'],plan['alpha']);initial=adapter_record(model);versions=frozen_parameter_versions(model)
    labels=task['labels'];groups=task['groups'];metrics=[]
    fold_items=list(task['folds'].items())[:1] if args.first_fold_only else list(task['folds'].items())
    for index,(fold_id,roles) in enumerate(fold_items):
        inner=roles['inner_training'];validation=roles['inner_validation'];final=roles['final_training'];query=roles['evaluation']
        folder=output/fold_id;folder.mkdir();one=perf_counter()
        ridge_models=fit_ridge_path(features[inner],labels[inner],plan['ridge_alphas'])
        ridge_choices=[{'alpha':m['alpha'],'validation_macro_mse':fraction_mse(predict_ridge(features[validation],m),labels[validation],groups[validation])} for m in ridge_models]
        best_index=min(range(len(ridge_models)),key=lambda i:ridge_choices[i]['validation_macro_mse']);ridge=ridge_models[best_index]
        restore_adapters(model,initial);head=NativeFractionReadout(model,ridge)
        zero=predict_fraction_readout(head,tokens,validation,plan['batch_size'])
        choices=[{'steps':0,'adapter_learning_rate':None,'validation_macro_mse':fraction_mse(zero,labels[validation],groups[validation])}]
        for learning_rate in plan['adapter_learning_rates']:
            for head_rate in plan.get('head_learning_rates',[plan['head_learning_rate']]):
                restore_adapters(model,initial);head=NativeFractionReadout(model,ridge)
                candidate_plan={**plan,'head_learning_rate':head_rate}
                choices.extend(train_fraction_readout(head,tokens,labels,groups,inner,candidate_plan,learning_rate,max(plan['steps']),plan['seed']+index,validation))
        selected=min(choices,key=lambda r:r['validation_macro_mse'])
        (folder/'selection.json').write_text(json.dumps({'ridge_choices':ridge_choices,'selected_ridge_alpha':ridge['alpha'],'choices':choices,'selected':selected},indent=2))
        (folder/'split.json').write_text(json.dumps({k:task['sample_ids'][roles[k]].tolist() for k in ('inner_training','inner_validation','final_training','evaluation')},indent=2))
        if args.inner_only:
            if frozen_parameter_versions(model)!=versions:raise RuntimeError('Frozen base changed during inner diagnostic')
            print('inner_only_fold_complete='+fold_id,flush=True);continue
        final_ridge=fit_ridge_path(features[final],labels[final],[ridge['alpha']])[0]
        restore_adapters(model,initial);head=NativeFractionReadout(model,final_ridge)
        final_plan={**plan,'head_learning_rate':selected.get('head_learning_rate') or plan['head_learning_rate']}
        train_fraction_readout(head,tokens,labels,groups,final,final_plan,selected['adapter_learning_rate'] or plan['adapter_learning_rates'][0],selected['steps'],plan['seed']+index)
        predicted=predict_fraction_readout(head,tokens,query,plan['batch_size'])
        checkpoint={'adapters':adapter_record(model),'head':{k:v.detach().cpu() for k,v in head.head.state_dict().items()},
                    'feature_mean':head.feature_mean.cpu(),'feature_scale':head.feature_scale.cpu()}
        torch.save(checkpoint,folder/'adaptation.pt');saved=torch.load(folder/'adaptation.pt',map_location='cpu',weights_only=True)
        restore_adapters(model,initial);replay_head=NativeFractionReadout(model,final_ridge);restore_adapters(model,saved['adapters'])
        replay_head.head.load_state_dict(saved['head'],strict=True)
        replay_head.feature_mean.copy_(saved['feature_mean'].to(replay_head.feature_mean.device));replay_head.feature_scale.copy_(saved['feature_scale'].to(replay_head.feature_scale.device))
        replay=predict_fraction_readout(replay_head,tokens,query,plan['batch_size']);np.testing.assert_allclose(replay,predicted,atol=1e-5,rtol=1e-5)
        if frozen_parameter_versions(model)!=versions or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError('Frozen base parameters changed or received gradients during adaptation')
        baseline=predict_ridge(features[query],final_ridge)
        np.savez_compressed(folder/'predictions.npz',native_adapted_selected=predicted,native_frozen_ridge=baseline,
            nominal_fractions=labels[query],cell_ids=task['sample_ids'][query],composition_groups=groups[query])
        for name,values in (('native_adapted_selected',predicted),('native_frozen_ridge',baseline)):
            mse=fraction_mse(values,labels[query],groups[query]);metrics.append({'fold':fold_id,'model':name,'nominal_fraction_macro_mse':mse,
                'nominal_fraction_macro_rmse':float(np.sqrt(mse)),'selected':selected if name=='native_adapted_selected' else {'steps':0},
                'fold_seconds_all_candidate_adaptation_and_refit':perf_counter()-one,'checkpoint_replay_verified':True,'scope':plan['scope']})
        print('native_adaptation_fold_complete='+fold_id,flush=True)
    if not args.inner_only:
        with (output/'metrics.jsonl').open('w') as f:
            for row in metrics:f.write(json.dumps(row)+'\n')
    artifacts={p.relative_to(output).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.rglob('*') if p.is_file() and p.name!='config.json'}
    result={**config,'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'loading':loading,'target_modules':target_modules,
        'native_replay_maximum_difference':difference,'frozen_base_versions_unchanged':True,'eligible_folds':len(fold_items),
        'planned_outer_folds':len(task['folds']),'outer_queries_evaluated':not args.inner_only,
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'seconds':perf_counter()-started,
        'trainable_adapter_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}
    (output/'completed.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
