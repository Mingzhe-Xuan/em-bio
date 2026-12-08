"""Original-budget State LoRA on all20 query-blind biological cases."""
import argparse,json,os
from pathlib import Path
from time import perf_counter


def main():
    started=perf_counter();p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-biological-lora-v1.json'))
    for name in ['input','input-status','native-root','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['model','run-id','expected-source']:p.add_argument('--'+name,required=True)
    p.add_argument('--diagnostic-only',action='store_true')
    p.add_argument('--integration-directory',type=Path)
    for name in ['integration-source','integration-manifest-sha256','integration-job-id']:p.add_argument('--'+name)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Real biological native adaptation requires Slurm and exact submitted source')
    if not a.diagnostic_only and not all([a.integration_directory,a.integration_source,a.integration_manifest_sha256,a.integration_job_id]):
        p.error('Full adaptation requires the complete successful two-case diagnostic producer')
    import numpy as np,torch
    from emfm.data.download import sha256_file
    from emfm.data.biological_fm.native import load_native_context,load_native_case,diagnostic_entries
    from emfm.models.biological_fm.encoding import MODELS,validated_views
    from emfm.models.biological_fm.lora import check_budget,fit_lora_case
    from emfm.models.state_embedding import load_state_embedding
    from emfm.models.lowrank_adaptation import install_state_lowrank,adapter_record
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan.read_text());root=validated_persistent_root(Path.cwd(),a.storage_root)
    if (settings['schema_version']!=1 or settings['models']!=['state100m','state600m'] or a.model not in settings['models']
            or settings['expected_cases']!={'kang':16,'baron':4} or settings['real_mixture_label_budget']!=0):
        raise ValueError('Exact original20-case biological State control required')
    for name,s in settings['pinned_files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha256_file(code/name)!=s:
            raise ValueError('Exact original budget, input and producer plans required')
    budget_path=code/'configs/native-proportion-adaptation-v2.json';budget=check_budget(json.loads(budget_path.read_text()))
    for path,base in [(a.input,root/'runs/deconvolution-biological-fm-inputs'),(a.native_root,root/'runs/biological-fm-native-frozen'),
                      (a.input_status,Path.cwd()/'logs')]:
        if path.is_symlink() or not path.resolve().is_relative_to(base):raise ValueError('Owned exact biological input/cache paths required')
    index,native,parents=load_native_context(a.input,a.input_status,a.native_root,Path.cwd()/'logs',a.model,code)
    scientific_files=['src/emfm/models/biological_fm/lora.py','src/emfm/data/biological_fm/native.py',
        'src/emfm/data/biological_fm/cache.py','scripts/biological_fm/lora.py',
        'src/emfm/models/lowrank_adaptation.py','src/emfm/models/proportion_adaptation.py',
        'src/emfm/models/state_token_adaptation.py','src/emfm/models/state_embedding.py',
        'src/emfm/models/deconvolution_baselines.py',MODELS[a.model][1]]
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'model':a.model,
        'protocol_sha256':sha256_file(plan),'budget_sha256':sha256_file(budget_path),'parents':parents,
        'diagnostic_only':a.diagnostic_only,'real_mixture_training_labels':0,'evaluation_truth_loaded':False,
        'scientific_files_sha256':{name:sha256_file(code/name) for name in scientific_files}}
    if not a.diagnostic_only:
        q=a.integration_directory
        if q.is_symlink() or not q.resolve().is_relative_to(root/'runs/biological-fm-native-lora-diagnostics'):
            raise ValueError('Owned exact integration directory required')
        d=validated_method_run(q,Path.cwd()/'logs'/('job-'+a.integration_job_id+'-status.json'),
            a.integration_source,a.integration_manifest_sha256)
        if (d['job_id']!=a.integration_job_id or not d['diagnostic_only'] or d['original_cases']!=2
                or d['diagnostic_datasets']!={'kang':1,'baron':1} or d['query_predictions_written']
                or not d['frozen_base_versions_unchanged'] or not d['native_loader_replay_verified'] or not d['checkpoint_replay_verified']
                or any(d[k]!=record[k] for k in ['model','protocol_sha256','budget_sha256','parents','scientific_files_sha256'])):
            raise ValueError('Exact successful original-budget diagnostic with zero query predictions required')
        record['integration']={'job_id':a.integration_job_id,'source':a.integration_source,'manifest_sha256':a.integration_manifest_sha256}
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated native CUDA GPU required')
    category='biological-fm-native-lora-diagnostics' if a.diagnostic_only else 'biological-fm-native-lora'
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,category,a.run_id,
        estimated_output_bytes=2**30,scratch_bytes=512*2**20)
    record['storage']=storage;(output/'config.json').write_text(json.dumps(record,indent=2))
    torch.manual_seed(budget['seed']);torch.cuda.reset_peak_memory_stats()
    directory,manifest=MODELS[a.model]
    inferer,loading=load_state_embedding(directory,
        'cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src',code/manifest)
    model=inferer.model;targets=install_state_lowrank(model,budget['rank'],budget['alpha']);initial=adapter_record(model)
    entries=diagnostic_entries(index) if a.diagnostic_only else list(enumerate(index));saved=[]
    for position,item in entries:
        task,views,captured=load_native_case(a.input,native,item,state_tokens=True)
        views=validated_views(views,a.model,len(task['sample_ids']))
        if int(captured['protein_rows'])!=loading['protein_rows']:raise ValueError('Actual original native protein table required')
        tokens={k:torch.from_numpy(captured[k]) for k in ['token_ids','weights','masks']}
        folder=output/item['directory'];folder.mkdir()
        selection,audit=fit_lora_case(model,initial,views['full'],tokens,task,budget,folder,position,inner_only=a.diagnostic_only)
        if audit['candidate_checkpoints']!=37 or not audit['frozen_base_versions_unchanged'] or not audit['checkpoint_replay_verified']:
            raise ValueError('All original37 checkpoints includingzero andunchangedbase required')
        (folder/'audit.json').write_text(json.dumps(audit,indent=2))
        saved.append({**item,'checkpoint_replay_verified':audit.get('checkpoint_replay_verified',False),
                      'selected':selection['selected'],'candidate_checkpoints':37})
        (output/'progress.json').write_text(json.dumps({'model':a.model,'cases_completed':len(saved),
            'planned_cases':len(entries),'diagnostic_only':a.diagnostic_only}))
        print('COMPLETED_ORIGINAL_BIOLOGICAL_LORA_CASE='+item['directory'],flush=True)
    (output/'index.json').write_text(json.dumps(saved,indent=2));(output/'loading.json').write_text(json.dumps(loading,indent=2))
    result={**record,'complete':True,'original_cases':len(saved),'diagnostic_datasets':{'kang':1,'baron':1} if a.diagnostic_only else None,
        'query_predictions_written':not a.diagnostic_only,'native_loader_replay_verified':True,'frozen_base_versions_unchanged':True,
        'checkpoint_replay_verified':True,'checkpoint_replay_scope':'inner-validation-only' if a.diagnostic_only else 'outer-query',
        'target_modules':targets,'seconds':perf_counter()-started,
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0),
        'artifacts':{q.relative_to(output).as_posix():{'size':q.stat().st_size,'sha256':sha256_file(q)}
                     for q in output.rglob('*') if q.is_file()}}
    (output/'completed.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'complete':True,'model':a.model,'diagnostic_only':a.diagnostic_only,'original_cases':len(saved)}),flush=True)


if __name__=='__main__':main()
