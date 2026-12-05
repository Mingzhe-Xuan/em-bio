"""Compare strict retained publisher weights against the author's native loader."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--asset-manifest',type=Path,required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--storage-root',type=Path);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real native model integration requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    import numpy as np
    import torch
    import geneformer
    from geneformer import perturber_utils
    from geneformer.emb_extractor import get_embs
    from emfm.data.download import sha256_file
    from emfm.data.geneformer_inputs import verify_native_install,load_native_token_cache
    from emfm.models.geneformer_embedding import load_native_geneformer,extract_native_geneformer
    if torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated CUDA GPU required')
    started=perf_counter();installed=verify_native_install(Path(geneformer.__file__).parent,'configs/geneformer-native-source.json')
    data,axes,c,d=load_native_token_cache(args.input_dir);version=c['model_version']
    tokenizer=geneformer.TranscriptomeTokenizer(nproc=1,model_version=version)
    manifest=json.loads(args.asset_manifest.read_text())
    if (version=='V1')!=(manifest['variant']=='Geneformer-V1-10M'):raise ValueError('Exact matching model/tokenizer version required')
    storage=None
    if args.storage_root:
        from emfm.infrastructure.persistent_workspace import persistent_task_output
        output,storage=persistent_task_output(Path.cwd(),args.storage_root,'geneformer-integration',args.run_id,estimated_output_bytes=32*1024**2)
    else:output=Path('runs/geneformer-integration')/args.run_id
    torch.cuda.reset_peak_memory_stats();model,loading=load_native_geneformer(args.model_dir,args.asset_manifest)
    query=data.select(list(range(min(2,len(data)))))
    actual=extract_native_geneformer(model,query,tokenizer,version,batch_size=1,layer_offsets=(0,-1))
    oracle=perturber_utils.load_model('Pretrained',0,str(args.model_dir),mode='eval')
    reference={}
    inverse={v:k for k,v in tokenizer.gene_token_dict.items()}
    for offset in (0,-1):
        for mode in (('cell',) if version=='V1' else ('cell','cls')):
            values=get_embs(oracle,query,emb_mode=mode,layer_to_quant=oracle.config.num_hidden_layers+offset,
                    pad_token_id=tokenizer.gene_token_dict['<pad>'],forward_batch_size=1,
                    token_gene_dict=inverse,special_token=tokenizer.special_token,silent=True)
            name=('mean' if mode=='cell' else 'cls')+('-last' if offset==0 else '-penultimate')
            reference[name]=values.detach().cpu().numpy()
    differences={}
    for key in actual:
        np.testing.assert_allclose(actual[key],reference[key],atol=1e-4,rtol=1e-4)
        differences[key]=float(np.max(np.abs(actual[key]-reference[key])))
    if not args.storage_root:output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'input_config_sha256':d['config_sha256'],'asset_manifest_sha256':sha256_file(args.asset_manifest),
            'dataset':c['dataset'],'model_version':version,'model_dir':str(args.model_dir),'native_installed':installed,
            'sample_ids':query['sample_id'],'persistent_storage':storage,
            'scope':'native-embedding-integration-only; no task fitting or comparison result'}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    np.savez_compressed(output/'native_replay.npz',**actual)
    done={**config,'config_sha256':sha256_file(output/'config.json'),'strict_loading':loading,
          'maximum_native_loader_difference':differences,'native_loader_attention_implementation':oracle.config._attn_implementation,
          'retained_loader_attention_implementation':model.config._attn_implementation,
          'native_loader_replay_verified':True,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'seconds':perf_counter()-started,
          'artifacts':{'native_replay.npz':{'size':(output/'native_replay.npz').stat().st_size,'sha256':sha256_file(output/'native_replay.npz')}}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
