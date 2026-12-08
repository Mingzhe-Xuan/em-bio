"""The original finite-budget State LoRA path on query-blind biological roles."""
from pathlib import Path
import json
import numpy as np
import torch
from emfm.data.biological_fm.cache import validate_task
from emfm.models.state_token_adaptation import native_token_embeddings
from emfm.models.lowrank_adaptation import adapter_record,restore_adapters,frozen_parameter_versions
from emfm.models.proportion_adaptation import NativeFractionReadout,predict_fraction_readout,train_fraction_readout
from emfm.models.deconvolution_baselines import fit_ridge_path,predict_ridge,fraction_mse


def check_budget(plan):
    expected={'rank':8,'alpha':8,'ridge_alphas':[.01,.1,1,10,100,1000],
        'adapter_learning_rates':[1e-6,1e-5,1e-4],'head_learning_rates':[1e-5,1e-4,1e-3],
        'steps':[1,5,25,100],'include_zero_step':True,'batch_size':8,'gradient_clip':1.,
        'weight_decay':1e-4,'seed':0,'head_learning_rate':1e-4,'training_objective':'unprojected-mse'}
    if any(plan.get(k)!=v for k,v in expected.items()):raise ValueError('Unchanged original native LoRAv2 budget required')
    return plan


def _save_and_replay(model,initial,head,ridge,tokens,rows,batch,path):
    prediction=predict_fraction_readout(head,tokens,rows,batch)
    checkpoint={'adapters':adapter_record(model),'head':{k:v.detach().cpu().clone() for k,v in head.head.state_dict().items()},
                'feature_mean':head.feature_mean.detach().cpu().clone(),'feature_scale':head.feature_scale.detach().cpu().clone()}
    torch.save(checkpoint,path);saved=torch.load(path,map_location='cpu',weights_only=True)
    restore_adapters(model,initial);replay_head=NativeFractionReadout(model,ridge);restore_adapters(model,saved['adapters'])
    replay_head.head.load_state_dict(saved['head'],strict=True)
    replay_head.feature_mean.copy_(saved['feature_mean'].to(replay_head.feature_mean.device))
    replay_head.feature_scale.copy_(saved['feature_scale'].to(replay_head.feature_scale.device))
    actual=predict_fraction_readout(replay_head,tokens,rows,batch)
    np.testing.assert_allclose(actual,prediction,atol=1e-5,rtol=1e-5)
    return prediction


def fit_lora_case(model,initial,features,tokens,task,plan,folder,case_index,*,inner_only=False):
    """No truth argument; final/query prediction is forbidden in diagnostic mode."""
    validate_task(task);folder=Path(folder);features=np.asarray(features)
    if (not folder.is_dir() or features.ndim!=2 or len(features)!=len(task['sample_ids'])
            or not np.isfinite(features).all() or type(case_index) is not int or case_index<0):
        raise ValueError('Owned new case directory, complete native features and original case index required')
    inner=task['inner_training'];validation=task['inner_validation'];final=task['final_training'];query=task['evaluation']
    labels=task['labels'];groups=task['groups'];batch=plan['batch_size'];restore_adapters(model,initial)
    versions=frozen_parameter_versions(model);base=[];model.eval()
    with torch.no_grad():
        for start in range(0,len(features),batch):
            r=slice(start,start+batch)
            base.append(native_token_embeddings(model,tokens['token_ids'][r],tokens['weights'][r],tokens['masks'][r]).cpu().numpy())
    replay=np.concatenate(base);np.testing.assert_allclose(replay,features,atol=1e-4,rtol=1e-4)
    difference=float(np.max(np.abs(replay-features)))
    ridges=fit_ridge_path(features[inner],labels[inner],plan['ridge_alphas'])
    ridge_choices=[{'alpha':m['alpha'],'validation_macro_mse':fraction_mse(predict_ridge(features[validation],m),labels[validation],groups[validation])} for m in ridges]
    ridge=ridges[min(range(len(ridges)),key=lambda j:ridge_choices[j]['validation_macro_mse'])]
    restore_adapters(model,initial);head=NativeFractionReadout(model,ridge)
    zero=predict_fraction_readout(head,tokens,validation,batch)
    choices=[{'steps':0,'adapter_learning_rate':None,'head_learning_rate':None,
              'validation_macro_mse':fraction_mse(zero,labels[validation],groups[validation])}]
    for learning_rate in plan['adapter_learning_rates']:
        for head_rate in plan['head_learning_rates']:
            restore_adapters(model,initial);head=NativeFractionReadout(model,ridge)
            choices.extend(train_fraction_readout(head,tokens,labels,groups,inner,
                {**plan,'head_learning_rate':head_rate},learning_rate,max(plan['steps']),plan['seed']+case_index,validation))
    selected=min(choices,key=lambda r:r['validation_macro_mse'])
    selection={'ridge_choices':ridge_choices,'selected_ridge_alpha':ridge['alpha'],'choices':choices,'selected':selected}
    (folder/'selection.json').write_text(json.dumps(selection,indent=2))
    (folder/'split.json').write_text(json.dumps({k:task['sample_ids'][task[k]].tolist()
        for k in ['inner_training','inner_validation','final_training','evaluation']},indent=2))
    if frozen_parameter_versions(model)!=versions:raise RuntimeError('Original frozen State parameters changed during selection')
    audit={'captured_token_replay_maximum_difference':difference,'frozen_base_versions_unchanged':True,
           'candidate_checkpoints':len(choices),'evaluation_truth_loaded':False,'query_predictions_written':not inner_only}
    if inner_only:
        restore_adapters(model,initial);head=NativeFractionReadout(model,ridge)
        smoke_plan={**plan,'head_learning_rate':selected['head_learning_rate'] or plan['head_learning_rate']}
        train_fraction_readout(head,tokens,labels,groups,inner,smoke_plan,
            selected['adapter_learning_rate'] or plan['adapter_learning_rates'][0],selected['steps'],plan['seed']+case_index)
        prediction=_save_and_replay(model,initial,head,ridge,tokens,validation,batch,folder/'inner-adaptation.pt')
        np.savez_compressed(folder/'inner_validation_replay.npz',prediction=prediction,sample_ids=task['sample_ids'][validation])
        if frozen_parameter_versions(model)!=versions:raise RuntimeError('Frozen base changed during diagnostic checkpoint replay')
        audit.update(checkpoint_replay_verified=True,checkpoint_replay_scope='inner-validation-only')
        restore_adapters(model,initial)
        return selection,audit
    final_ridge=fit_ridge_path(features[final],labels[final],[ridge['alpha']])[0]
    restore_adapters(model,initial);head=NativeFractionReadout(model,final_ridge)
    final_plan={**plan,'head_learning_rate':selected['head_learning_rate'] or plan['head_learning_rate']}
    train_fraction_readout(head,tokens,labels,groups,final,final_plan,
        selected['adapter_learning_rate'] or plan['adapter_learning_rates'][0],selected['steps'],plan['seed']+case_index)
    prediction=_save_and_replay(model,initial,head,final_ridge,tokens,query,batch,folder/'adaptation.pt')
    if frozen_parameter_versions(model)!=versions or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError('Frozen State parameters changed or received gradients during adaptation')
    np.savez_compressed(folder/'predictions.npz',**{'native-inner-selected':prediction,
        'native-frozen-ridge':predict_ridge(features[query],final_ridge),'sample_ids':task['sample_ids'][query]})
    audit.update(checkpoint_replay_verified=True,checkpoint_replay_scope='outer-query')
    restore_adapters(model,initial)
    return selection,audit
