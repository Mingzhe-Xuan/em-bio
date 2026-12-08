"""Slurm-only original native encoder/kernel controls on all20 biological cases."""
import argparse,json,os
from pathlib import Path
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-biological-native-frozen-v1.json'))
    for name in ['input','input-status','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['model','expected-source','run-id']:p.add_argument('--'+name,required=True)
    p.add_argument('--state-panel-policy',choices=['publisher-default','measured-panel-v1'],default='publisher-default')
    p.add_argument('--extra-model-profile',choices=['original316-v1'])
    p.add_argument('--model-directory',type=Path)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual biological native encoding and fitting require Slurm and exact submitted source')
    if a.model.startswith('geneformer') and a.state_panel_policy!='publisher-default':
        p.error('State panel compatibility policy is restricted to State controls')
    import numpy as np,torch
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.data.biological_fm.cache import load_prepared,validate_task
    from emfm.models.biological_fm.encoding import BiologicalNativeEncoder,MODELS,EXTRA_MODELS,resolve_model_spec
    from emfm.models.biological_fm.readouts import fit_frozen
    from emfm.models.deconvolution_baselines import predict_ridge,predict_rbf
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    started=perf_counter();code=Path(__file__).resolve().parents[2];plan=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan.read_text());spec=settings['input_parent'];root=validated_persistent_root(Path.cwd(),a.storage_root)
    expected_models=EXTRA_MODELS if a.extra_model_profile else MODELS
    resolve_model_spec(a.model,extra_model_profile=a.extra_model_profile,model_directory=a.model_directory)
    if a.extra_model_profile and (a.model_directory.is_symlink() or not a.model_directory.is_dir()
            or not a.model_directory.resolve().is_relative_to(root/'models')):
        raise ValueError('Owned persistent original316 model directory required')
    if (settings['schema_version']!=1 or settings['expected_cases']!={'kang':16,'baron':4}
            or set(settings['models'])!=set(expected_models) or a.model not in expected_models or settings['real_mixture_label_budget']!=0
            or settings['alphas']!=[.01,.1,1,10,100,1000] or settings['rbf_bandwidths']!=[.3,1,3]
            or settings['kernels']!=['linear','rbf'] or a.input.is_symlink()
            or not a.input.resolve().is_relative_to(root/'runs/deconvolution-biological-fm-inputs')
            or a.input_status.is_symlink() or not a.input_status.resolve().is_relative_to(Path.cwd()/'logs')
            or sha256_file(a.input_status)!=spec['status_sha256']):
        raise ValueError('Exact original20 native families, original grid/budget and owned input producer required')
    index,parent=load_prepared(a.input,a.input_status,spec['source'],spec['manifest_sha256'])
    if parent['job_id']!=spec['job_id'] or parent['protocol_sha256']!=spec['protocol_sha256']:
        raise ValueError('Exact original biological input job and protocol required')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated native GPU required')
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'biological-fm-native-frozen',a.run_id,
        estimated_output_bytes=512*2**20,scratch_bytes=512*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(plan),
        'input_source':spec['source'],'input_manifest_sha256':spec['manifest_sha256'],'input_directory':str(a.input),
        'model':a.model,'storage':storage,'real_mixture_training_labels':0,'evaluation_truth_loaded':False,
        'state_panel_policy':a.state_panel_policy}
    if a.extra_model_profile:record.update(extra_model_profile=a.extra_model_profile,model_directory=str(a.model_directory))
    (output/'config.json').write_text(json.dumps(record,indent=2));torch.cuda.reset_peak_memory_stats()
    encoder=BiologicalNativeEncoder(a.model,output,code,state_panel_policy=a.state_panel_policy,
        extra_model_profile=a.extra_model_profile,model_directory=a.model_directory);saved=[]
    for item in index:
        name=item['directory'];folder=output/name;folder.mkdir()
        with np.load(a.input/name/'task.npz',allow_pickle=False) as z:task=validate_task({k:z[k] for k in z.files})
        counts=sparse.load_npz(a.input/name/'counts.npz')
        if counts.shape!=(len(task['sample_ids']),len(task['gene_ids'])):raise ValueError('Exact original complete raw rows and genes required')
        views,tokens,audit=encoder.encode(counts,task['gene_ids'],task['sample_ids'].tolist())
        np.savez_compressed(folder/'views.npz',**views)
        if tokens:np.savez_compressed(folder/'native_inputs.npz',**tokens)
        (folder/'encoding.json').write_text(json.dumps(audit,indent=2))
        predictions,models,selections,seconds=fit_frozen(views,task,a.model,settings['alphas'],settings['rbf_bandwidths'])
        for view,model in models.items():
            checkpoint=folder/(view+'_model.npz');np.savez_compressed(checkpoint,**model)
            predict=predict_ridge if selections[view]['selected']['kernel']=='linear' else predict_rbf
            with np.load(checkpoint,allow_pickle=False) as z:restored={k:z[k] for k in z.files}
            np.testing.assert_allclose(predict(views[view][task['evaluation']],restored),predictions[view],atol=1e-10,rtol=1e-10)
        np.savez_compressed(folder/'predictions.npz',**predictions,sample_ids=task['sample_ids'][task['evaluation']])
        (folder/'selection.json').write_text(json.dumps(selections,indent=2))
        (folder/'split.json').write_text(json.dumps({k:task['sample_ids'][task[k]].tolist()
            for k in ['inner_training','inner_validation','final_training','evaluation']},indent=2))
        saved.append({**item,'native_views':list(views),'checkpoint_replay_verified':True,'head_seconds':seconds})
        (output/'progress.json').write_text(json.dumps({'model':a.model,'cases_completed':len(saved),'expected_cases':20}))
        print('COMPLETED_BIOLOGICAL_NATIVE_FROZEN_CASE='+name,flush=True)
    (output/'index.json').write_text(json.dumps(saved,indent=2))
    (output/'loading.json').write_text(json.dumps({'model':encoder.loading,'native_install':encoder.install,
        'native_loader_gate':encoder.native_loader_gate},indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'original_cases':20,
        'checkpoint_replay_verified':True,'native_loader_replay_verified':True,'seconds':perf_counter()-started,
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0),
        'artifacts':{q.relative_to(output).as_posix():{'size':q.stat().st_size,'sha256':sha256_file(q)}
            for q in output.rglob('*') if q.is_file()}},indent=2))
    print(json.dumps({'complete':True,'original_cases':20,'model':a.model,'evaluation_truth_loaded':False}),flush=True)


if __name__=='__main__':main()
