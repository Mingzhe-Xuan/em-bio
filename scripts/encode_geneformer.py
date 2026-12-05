"""Encode every original native Geneformer row after same-input native replay."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--asset-manifest',type=Path,required=True)
    parser.add_argument('--integration-dir',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--storage-root',type=Path)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Real native encoding requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..') or args.batch_size<1:
        parser.error('Basename run ID and positive batch size required')
    storage=None
    if args.storage_root:
        from emfm.infrastructure.persistent_workspace import persistent_task_output
        output,storage=persistent_task_output(Path.cwd(),args.storage_root,'geneformer-embeddings',args.run_id,estimated_output_bytes=64*1024**2)
    else:
        output=Path('runs/geneformer-embeddings')/args.run_id
        if output.exists() or output.is_symlink():raise FileExistsError('Refuse to replace an existing encoding')
    import numpy as np
    import torch
    import geneformer
    from emfm.data.download import sha256_file
    from emfm.data.geneformer_inputs import verify_native_install,load_native_token_cache
    from emfm.data.geneformer_embeddings import verify_native_gate,validate_embedding_axes
    from emfm.models.geneformer_embedding import load_native_geneformer,extract_native_geneformer
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise ValueError('Exactly one allocated CUDA GPU required')
    started=perf_counter()
    installed=verify_native_install(Path(geneformer.__file__).parent,'configs/geneformer-native-source.json')
    data,axes,inputs,input_done=load_native_token_cache(args.input_dir)
    replay,gate=verify_native_gate(args.integration_dir,input_done,args.asset_manifest,axes['sample_ids'])
    version=inputs['model_version']
    tokenizer=geneformer.TranscriptomeTokenizer(nproc=1,model_version=version)
    torch.cuda.reset_peak_memory_stats()
    model,loading=load_native_geneformer(args.model_dir,args.asset_manifest)
    torch.cuda.synchronize();encode_started=perf_counter()
    views=extract_native_geneformer(model,data,tokenizer,version,batch_size=args.batch_size,layer_offsets=(0,-1))
    torch.cuda.synchronize();encoding_seconds=perf_counter()-encode_started
    validate_embedding_axes(views,axes,version,loading.get('variant'),
        allow_individual_references=inputs['dataset']=='morandini-raw-flow-observables')
    differences={}
    for name,reference in replay.items():
        actual=views[name][:len(reference)]
        np.testing.assert_allclose(actual,reference,atol=1e-4,rtol=1e-4)
        differences[name]=float(np.max(np.abs(actual-reference)))
    if not args.storage_root:output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'dataset':inputs['dataset'],'model_version':version,'input_directory':str(args.input_dir),
        'input_config_sha256':input_done['config_sha256'],'source':inputs['source'],
        'asset_manifest_sha256':sha256_file(args.asset_manifest),'model_directory':str(args.model_dir),
        'integration_directory':str(args.integration_dir),'integration_config_sha256':gate['config_sha256'],
        'installed_native':installed,'batch_size':args.batch_size,'persistent_storage':storage,
        'scope':'Complete frozen native representations; no labels, task fitting or model accuracy result'}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    np.savez_compressed(output/'embeddings.npz',**views)
    np.savez_compressed(output/'axes.npz',**axes)
    (output/'loading.json').write_text(json.dumps(loading,indent=2))
    done={**config,'config_sha256':sha256_file(output/'config.json'),'native_replay_verified':True,
        'maximum_integration_replay_difference':differences,'measured_samples':input_done['measured_samples'],
        'pure_reference_pools':input_done['pure_reference_pools'],'individual_reference_samples':input_done.get('individual_reference_samples',0),
        'total_samples':len(data),
        'encoding_seconds':encoding_seconds,'total_seconds':perf_counter()-started,
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0),
        'artifacts':{name:{'size':(output/name).stat().st_size,'sha256':sha256_file(output/name)}
                     for name in ('embeddings.npz','axes.npz','loading.json')}}
    (output/'completed.json').write_text(json.dumps(done,indent=2))
    print(json.dumps(done),flush=True)


if __name__=='__main__':main()
