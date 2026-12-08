"""Two exact original first-case LoRA fits to diagnose profiler replay differences."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['layout','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    p.add_argument('--model',choices=['state100m','state600m'],required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual LoRA replay diagnosis requires Slurm and exact submitted source')
    import gc,hashlib,numpy as np,torch
    from emfm.data.download import sha256_file
    from emfm.data.biological_fm.native import load_native_context,load_native_case
    from emfm.models.biological_fm.encoding import MODELS
    from emfm.models.biological_fm.lora import check_budget,fit_lora_case
    from emfm.models.state_embedding import load_state_embedding
    from emfm.models.lowrank_adaptation import install_state_lowrank,adapter_record
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.efficiency.comparison import selection_signature
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),a.storage_root);code=Path(__file__).resolve().parents[2]
    if (a.layout.is_symlink() or not a.layout.resolve().is_relative_to(root/'cache/efficiency-v1')
            or sha256_file(a.layout)!=a.layout_sha256):raise ValueError('Exact original immutable layout required')
    layout=json.loads(a.layout.read_text());native=layout['native'][a.model+'|frozen'];adapt=layout['native'][a.model+'|lora'];prepared=layout['prepared']
    for spec,category in [(native,'biological-fm-native-frozen'),(adapt,'biological-fm-native-lora'),(prepared,'deconvolution-biological-fm-inputs')]:
        folder,status=Path(spec['directory']),Path(spec['status'])
        if (folder.is_symlink() or not folder.resolve().is_relative_to(root/'runs'/category)
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs')
                or sha256_file(status)!=spec['status_sha256']):raise ValueError('Exact original owned input/model producers required')
        done=validated_method_run(folder,status,spec['source'],spec['manifest_sha256'])
        if category=='biological-fm-native-lora':adapter_done=done
    for name,expected in adapter_done['scientific_files_sha256'].items():
        if sha256_file(code/name)!=expected:raise ValueError('Original scientific code must remain byte-identical: '+name)
    index,native_folder,parents=load_native_context(Path(prepared['directory']),Path(prepared['status']),
        Path(native['directory']).parent,Path.cwd()/'logs',a.model,code)
    item=index[0]
    if item['dataset']!='kang':raise ValueError('Only exact first original case0, with no unobserved training prefix, supported')
    budget=check_budget(json.loads((code/'configs/native-proportion-adaptation-v2.json').read_text()))
    task,views,captured=load_native_case(Path(prepared['directory']),native_folder,item,state_tokens=True)
    original=Path(adapt['directory'])/item['directory'];old_selection=json.loads((original/'selection.json').read_text())
    with np.load(original/'predictions.npz',allow_pickle=False) as z:expected_prediction=z['native-inner-selected'].copy()
    original_checkpoint=torch.load(original/'adaptation.pt',map_location='cpu',weights_only=True)
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'efficiency-lora-probes',a.run_id,
        estimated_output_bytes=2**30,scratch_bytes=512*2**20)
    def digest(value):return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    summaries=[];initials=[];predictions=[]
    for repeat in range(2):
        torch.manual_seed(budget['seed']);torch.cuda.reset_peak_memory_stats()
        directory,manifest=MODELS[a.model]
        inferer,loading=load_state_embedding(directory,'cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src',code/manifest)
        model=inferer.model;install_state_lowrank(model,budget['rank'],budget['alpha']);initial=adapter_record(model)
        initials.append({k:digest(v) for k,v in initial['weights'].items()})
        cpu_rng=digest(torch.get_rng_state());cuda_rng=[digest(v) for v in torch.cuda.get_rng_state_all()]
        tokens={k:torch.from_numpy(captured[k]) for k in ['token_ids','weights','masks']}
        folder=output/('repeat-'+str(repeat));folder.mkdir()
        selection,audit=fit_lora_case(model,initial,views['full'],tokens,task,budget,folder,0)
        with np.load(folder/'predictions.npz',allow_pickle=False) as z:prediction=z['native-inner-selected'].copy()
        predictions.append(prediction)
        own=torch.load(folder/'adaptation.pt',map_location='cpu',weights_only=True)
        distances={k:float(torch.max(torch.abs(own['adapters']['weights'][k]-original_checkpoint['adapters']['weights'][k]))) for k in initial['weights']}
        row=dict(repeat=repeat,initial_adapter_sha256=initials[-1],cpu_rng_before_fit_sha256=cpu_rng,cuda_rng_before_fit_sha256=cuda_rng,
            native_input_array_sha256={k:hashlib.sha256(captured[k].tobytes()).hexdigest() for k in ['token_ids','weights','masks']},
            original_native_feature_sha256=hashlib.sha256(views['full'].tobytes()).hexdigest(),
            maximum_prediction_difference_from_original=float(np.max(np.abs(prediction-expected_prediction))),
            exact_prediction_equal_to_original=bool(np.array_equal(prediction,expected_prediction)),
            original_discrete_selection_replayed=selection_signature(selection)==selection_signature(old_selection),
            original_selected=old_selection['selected'],selected=selection['selected'],
            maximum_final_adapter_difference_from_original=max(distances.values()),audit=audit,
            maximum_initial_A_difference_from_original_final=max(float(torch.max(torch.abs(initial['weights'][k]-original_checkpoint['adapters']['weights'][k]))) for k in initial['weights'] if k.endswith('lora_A')))
        summaries.append(row);(output/'progress.json').write_text(json.dumps(dict(completed_repeats=len(summaries),planned_repeats=2)))
        print('ACTUAL_ORIGINAL_LORA_PROBE',json.dumps(row),flush=True)
        del own,selection,initial,model,inferer,tokens;gc.collect();torch.cuda.empty_cache()
    summary=dict(model=a.model,case=item['fold'],case_index=0,original37_budget_unchanged=True,query_truth_loaded=False,
        cached_original_native_inputs_and_features=True,original_fresh_model_lifecycle=True,
        repeated_initial_adapters_byte_identical=initials[0]==initials[1],
        repeated_prediction_maximum_difference=float(np.max(np.abs(predictions[0]-predictions[1]))),results=summaries,
        scientific_timing_comparison_completed=False)
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    (output/'completed.json').write_text(json.dumps(dict(source_commit=a.expected_source,job_id=os.environ['SLURM_JOB_ID'],
        storage=storage,complete=True,layout_sha256=a.layout_sha256,**summary,artifacts={
            q.relative_to(output).as_posix():{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.rglob('*') if q.is_file()}),indent=2))


if __name__=='__main__':main()
