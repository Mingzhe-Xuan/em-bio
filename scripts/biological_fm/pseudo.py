"""Original-budget native Geneformer pseudo-supervision on all20 biological cases."""
import argparse,json,os
from pathlib import Path
from time import perf_counter


def main():
    started=perf_counter();p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-biological-pseudo-v1.json'))
    for name in ['input','input-status','native-root','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['model','run-id','expected-source']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Real biological native pseudo encoding and fitting require Slurm and exact submitted source')
    import numpy as np,torch
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.data.biological_fm.native import load_native_context,load_native_case
    from emfm.models.biological_fm.encoding import BiologicalNativeEncoder,validated_views
    from emfm.models.biological_fm.pseudo import check_budget,fit_pseudo_case
    from emfm.models.lowrank_adaptation import frozen_parameter_versions
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan.read_text());root=validated_persistent_root(Path.cwd(),a.storage_root)
    if (settings['schema_version']!=1 or settings['models']!=['geneformer-v1','geneformer-cancer104m']
            or a.model not in settings['models'] or settings['expected_cases']!={'kang':16,'baron':4}
            or settings['real_mixture_label_budget']!=0):raise ValueError('Exact original native biological pseudo control scope required')
    for name,sha in settings['pinned_files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha256_file(code/name)!=sha:
            raise ValueError('Exact original pseudo budget and biological input/cache plans required')
    budget_path=code/'configs/pseudomixture-readout-v1.json';budget=check_budget(json.loads(budget_path.read_text()))
    for path,base in [(a.input,root/'runs/deconvolution-biological-fm-inputs'),(a.native_root,root/'runs/biological-fm-native-frozen'),
                      (a.input_status,Path.cwd()/'logs')]:
        if path.is_symlink() or not path.resolve().is_relative_to(base):raise ValueError('Owned original biological input and native-cache paths required')
    index,native,parents=load_native_context(a.input,a.input_status,a.native_root,Path.cwd()/'logs',a.model,code)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated native CUDA GPU required')
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'biological-fm-native-pseudo',a.run_id,
        estimated_output_bytes=2*2**30,scratch_bytes=2**30)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'model':a.model,
        'protocol_sha256':sha256_file(plan),'budget_sha256':sha256_file(budget_path),'parents':parents,'storage':storage,
        'real_mixture_training_labels':0,'evaluation_truth_loaded':False}
    (output/'config.json').write_text(json.dumps(record,indent=2));torch.manual_seed(0);torch.cuda.reset_peak_memory_stats()
    encoder=BiologicalNativeEncoder(a.model,output,code);model=encoder.encoder.model;versions=frozen_parameter_versions(model)
    if any(p.requires_grad for p in model.parameters()):raise ValueError('Entire original pretrained encoder must remain frozen')
    saved=[]
    for position,item in enumerate(index):
        task,views,_=load_native_case(a.input,native,item);views=validated_views(views,a.model,len(task['sample_ids']))
        counts=sparse.load_npz(a.input/item['directory']/'counts.npz');folder=output/item['directory'];folder.mkdir()
        selection,audit=fit_pseudo_case(encoder,counts,task,views,budget,folder,position,device='cuda')
        if audit['candidate_checkpoints']!=6*len(views) or audit['actual_pseudo_samples_per_phase']!=1024:
            raise ValueError('Every original pseudo/MLP candidate and fixed native view required')
        if frozen_parameter_versions(model)!=versions or any(p.grad is not None for p in model.parameters()):
            raise RuntimeError('Frozen native encoder changed or received gradients during pseudo-head fitting')
        (folder/'audit.json').write_text(json.dumps(audit,indent=2))
        saved.append({**item,'checkpoint_replay_verified':True,'selected':selection['selected'],'native_views':list(views)})
        (output/'progress.json').write_text(json.dumps({'model':a.model,'cases_completed':len(saved),'planned_cases':20}))
        print('COMPLETED_ORIGINAL_BIOLOGICAL_PSEUDO_CASE='+item['directory'],flush=True)
    (output/'index.json').write_text(json.dumps(saved,indent=2))
    (output/'loading.json').write_text(json.dumps({'loading':encoder.loading,'installed':encoder.install,
        'native_loader_gate':encoder.native_loader_gate},indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'original_cases':20,
        'native_loader_replay_verified':True,'checkpoint_replay_verified':True,'frozen_base_versions_unchanged':True,
        'query_predictions_written':True,'seconds':perf_counter()-started,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'gpu':torch.cuda.get_device_name(0),'artifacts':{q.relative_to(output).as_posix():{'size':q.stat().st_size,'sha256':sha256_file(q)}
            for q in output.rglob('*') if q.is_file()}},indent=2))
    print(json.dumps({'complete':True,'model':a.model,'original_cases':20}),flush=True)


if __name__=='__main__':main()
