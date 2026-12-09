"""Original biological native pipelines with fitting and fresh query encoding."""
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from .telemetry import StageRecorder


def load_task(prepared,item):
    from emfm.data.biological_fm.cache import validate_task
    folder=Path(prepared)/item['directory']
    with np.load(folder/'task.npz',allow_pickle=False) as z:task=validate_task({k:z[k].copy() for k in z.files})
    counts=sparse.load_npz(folder/'counts.npz')
    if counts.shape!=(len(task['sample_ids']),len(task['gene_ids'])):raise ValueError('Entire original measured native fold required')
    return counts,task


def ridge_predictions(views,models,selections):
    from emfm.models.deconvolution_baselines import predict_ridge,predict_rbf
    values={name:(predict_ridge if selections[name]['selected']['kernel']=='linear' else predict_rbf)(views[name],record)
        for name,record in models.items()}
    values['native-inner-selected']=values[selections['native-inner-selected']['selected_feature_space']]
    return values


def run_native(prepared,item,model,adaptation,case_index,code,*,mode,output,state_query_mode='independent-query',state_lora_budget_audit=False,
               native_extension_profile=None,native_extension_model_directory=None):
    if (mode not in ['cold','warm'] or adaptation not in ['frozen','lora','pseudo']
            or (adaptation=='lora' and not model.startswith('state'))
            or (adaptation=='pseudo' and not model.startswith('geneformer'))
            or (state_lora_budget_audit and adaptation!='lora')
            or type(case_index) is not int or case_index<0
            or state_query_mode not in ['independent-query','original-tokenizer-context']):
        raise ValueError('Original native model/adaptation and exact case seed required')
    from .original316 import worker_options
    extension=worker_options(model,adaptation,native_extension_profile,native_extension_model_directory)
    import torch
    from emfm.models.biological_fm.encoding import BiologicalNativeEncoder
    from emfm.models.biological_fm.readouts import fit_frozen
    from emfm.models.biological_fm.lora import check_budget as lora_budget,fit_lora_case
    from emfm.models.biological_fm.pseudo import check_budget as pseudo_budget,fit_pseudo_case
    from emfm.models.lowrank_adaptation import install_state_lowrank,adapter_record,restore_adapters
    from emfm.models.proportion_adaptation import NativeFractionReadout,project_simplex_torch
    from emfm.models.synthetic_readout import predict_synthetic_head
    from emfm.models.deconvolution_baselines import fit_ridge_path
    output,code=Path(output),Path(code);recorder=StageRecorder(cuda=torch.cuda)
    with recorder.stage('source_input_loading'):
        counts,task=load_task(prepared,item)
        frozen=json.loads((code/('configs/deconvolution-biological-native-original316-v1.json' if extension
                                 else 'configs/deconvolution-biological-native-frozen-v1.json')).read_text())
        budget=(lora_budget(json.loads((code/'configs/native-proportion-adaptation-v2.json').read_text())) if adaptation=='lora'
            else pseudo_budget(json.loads((code/'configs/pseudomixture-readout-v1.json').read_text())) if adaptation=='pseudo' else None)
    with recorder.stage('strict_native_model_loading'):
        torch.manual_seed(0)
        encoder=BiologicalNativeEncoder(model,output,code,state_panel_policy='measured-panel-v1' if model.startswith('state') else 'publisher-default',**extension)
        # Initial adapters must follow model loading, before encode resets RNGs.
        cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all()
    with recorder.stage('all_source_and_query_native_encoding_with_integrity_replay'):
        views,captured,encoding=encoder.encode(counts,task['gene_ids'],task['sample_ids'].tolist())
    fit_folder=output/'fit';fit_folder.mkdir();selection=None;refit_audit=None
    with recorder.stage('original_source_head_selection_and_first_query'):
        if adaptation=='frozen':
            predictions,models,selections,_=fit_frozen(views,task,model,frozen['alphas'],frozen['rbf_bandwidths'])
            selection=selections
        elif adaptation=='lora':
            torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(cuda_rng)
            install_state_lowrank(encoder.encoder.model,budget['rank'],budget['alpha']);initial=adapter_record(encoder.encoder.model)
            tokens={k:torch.from_numpy(captured[k]) for k in ['token_ids','weights','masks']}
            selection,audit=fit_lora_case(encoder.encoder.model,initial,views['full'],tokens,task,budget,fit_folder,case_index)
            if audit['candidate_checkpoints']!=37 or not audit['checkpoint_replay_verified'] or not audit['frozen_base_versions_unchanged']:
                raise ValueError('Full unchanged37-checkpoint native adaptation required')
            if state_lora_budget_audit:
                from .state_lora import worker_audit
                refit_audit=worker_audit(code,model,initial,task,views,captured,budget,audit)
            saved=torch.load(fit_folder/'adaptation.pt',map_location='cpu',weights_only=True)
            ridge=fit_ridge_path(views['full'][task['final_training']],task['labels'][task['final_training']],[selection['selected_ridge_alpha']])[0]
            head=NativeFractionReadout(encoder.encoder.model,ridge);head.head.load_state_dict(saved['head'],strict=True)
            head.feature_mean.copy_(saved['feature_mean'].to(head.feature_mean.device));head.feature_scale.copy_(saved['feature_scale'].to(head.feature_scale.device))
            restore_adapters(encoder.encoder.model,saved['adapters']);head.eval()
            with np.load(fit_folder/'predictions.npz',allow_pickle=False) as z:predictions={k:z[k].copy() for k in z.files if k!='sample_ids'}
        else:
            selection,audit=fit_pseudo_case(encoder,counts,task,views,budget,fit_folder,case_index)
            if audit['actual_pseudo_samples_per_phase']!=1024 or not audit['checkpoint_replay_verified']:
                raise ValueError('Full original1024-sample-per-phase native pipeline required')
            with np.load(fit_folder/'predictions.npz',allow_pickle=False) as z:predictions={k:z[k].copy() for k in z.files if k!='sample_ids'}
            heads={}
            for view in views:
                with np.load(fit_folder/(view+'_head.npz'),allow_pickle=False) as z:heads[view]={k:z[k].copy() for k in z.files}
    arrays={'cold_query_prediction__'+k:v.copy() for k,v in predictions.items()};calls=[{'label':'cold_query','qualified':True,'new_native_inference_called':True,'answer_cache_used':False}]
    warm_context_audits=[]
    if mode=='warm':
        rows=task['evaluation'];query=counts[rows];ids=task['sample_ids'][rows].tolist()
        for i in range(6):
            label='warmup_query' if i==0 else 'warm_query_'+str(i)
            with recorder.stage(label):
                if model.startswith('state') and state_query_mode=='original-tokenizer-context':
                    from .state_query import original_query_contexts,frozen_views,adapted_prediction
                    contexts,context_audit=original_query_contexts(encoder,counts,task,captured);warm_context_audits.append(context_audit)
                    from time import perf_counter
                    torch.cuda.synchronize();query_started=perf_counter()
                    value=(ridge_predictions(frozen_views(encoder,contexts),models,selections) if adaptation=='frozen'
                        else {'native-inner-selected':adapted_prediction(head,contexts,budget['batch_size'])})
                    torch.cuda.synchronize();context_audit['query_forward_and_head_seconds_cuda_synchronized']=perf_counter()-query_started
                else:
                    live,_,_=encoder.encode(query,task['gene_ids'],ids)
                    if adaptation=='frozen':value=ridge_predictions(live,models,selections)
                    elif adaptation=='pseudo':
                        value={view:predict_synthetic_head(live[view],h,device='cuda') for view,h in heads.items()}
                        value['native-inner-selected']=value[selection['selected']['view']]
                    else:
                        with torch.no_grad():
                            x=torch.as_tensor(live['full'],device=head.feature_mean.device,dtype=torch.float32)
                            value={'native-inner-selected':project_simplex_torch(head.head((x-head.feature_mean)/head.feature_scale)).cpu().numpy()}
            for key,prediction in value.items():
                np.testing.assert_allclose(prediction,predictions[key],atol=1e-4,rtol=1e-4)
                arrays[label+'_prediction__'+key]=prediction.copy()
            calls.append({'label':label,'qualified':True,'new_native_inference_called':True,'query_features_recomputed':True,'answer_cache_used':False})
    np.savez_compressed(output/'outputs.npz',**arrays,sample_ids=task['sample_ids'][task['evaluation']])
    (output/'selection.json').write_text(json.dumps(selection,indent=2))
    report={'method':model+'|'+adaptation,'dataset':item['dataset'],'fold':item['fold'],'mode':mode,'calls':calls,
        'stages':recorder.records,'query_truth_loaded':False,'whole_original_fold':True,
        'native_model_loading':encoder.loading,'original_case_index':case_index,'all_fixed_views_retained':list(views),
        'independent_loader_and_native_integrity_replay_charged_in_encoding_stage':True,
        'state_warm_query_mode':state_query_mode,'state_warm_context_audits':warm_context_audits,
        'state_lora_budget_audit':refit_audit,
        'warm_query_native_features_and_predictions_recomputed':True,'source_and_head_resident_in_warm_queries':True,
        'GPU':torch.cuda.get_device_name(0),'cuda_capability':list(torch.cuda.get_device_capability(0))}
    from .environment import runtime_versions
    if extension:report.update(native_extension_profile=native_extension_profile,native_extension_model_directory=str(native_extension_model_directory))
    report['runtime_versions']=runtime_versions()
    (output/'timings.json').write_text(json.dumps(report,indent=2));return report
