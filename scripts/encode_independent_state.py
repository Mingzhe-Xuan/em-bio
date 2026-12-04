"""Strict native State encodings for independent bulk libraries and pure pools."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
    p.add_argument('--protocol',type=Path,default=Path('configs/independent-cellmix-v1.json'))
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--asset-manifest',type=Path,required=True)
    p.add_argument('--state-source',type=Path,default=Path('cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src'))
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--save-native-inputs',action='store_true');args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real independent native encoding requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..') or args.batch_size<1:p.error('Basename run ID and positive batch size required')
    import anndata
    import numpy as np
    import pandas as pd
    from scipy import sparse
    import torch
    from emfm.data.download import sha256_file
    from emfm.data.independent_task import load_independent_cache
    from emfm.data.independent_embedding import align_mixed_native_symbols
    from emfm.data.cellbench_embedding import load_symbol_dictionary
    from emfm.data.state_input import prepare_native_state_counts
    from emfm.models.state_embedding import load_state_embedding
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated CUDA GPU required')
    started=perf_counter();plan=json.loads(args.protocol.read_text());data,folds,source=load_independent_cache(plan)
    output=Path('runs/independent-representation')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    mapping,dictionary=load_symbol_dictionary('cache/foundation-source-archives','configs/geneformer-native-source.json')
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(args.protocol),
        'model_dir':str(args.model_dir),'asset_manifest':str(args.asset_manifest),'source_config_sha256':source['config_sha256'],'dictionary':dictionary,
        'save_native_inputs':args.save_native_inputs,'scope':plan['scope']};(output/'config.json').write_text(json.dumps(config,indent=2))
    torch.cuda.reset_peak_memory_stats();inferer,loading=load_state_embedding(args.model_dir,args.state_source,args.asset_manifest)
    counts,vocabulary,coverage=align_mixed_native_symbols(data['values'],data['gene_ids'],mapping,inferer.protein_embeds)
    np.savez_compressed(output/'vocabulary.npz',**vocabulary)
    refs=folds[plan['mixtures'][0]]['reference']
    pools=[sparse.csr_matrix(counts[refs[data['pure_components'][refs]==k]].sum(axis=0)) for k in range(len(plan['component_order']))]
    raw=sparse.vstack([counts]+pools,format='csr');encoder_counts,input_record=prepare_native_state_counts(raw,'raw')
    if input_record['raw_heuristic_ambiguous_cells']:raise ValueError('Native raw count branch must be numerically unambiguous')
    ids=data['sample_ids'].tolist()+['pure-pooled:'+k for k in plan['component_order']]
    adata=anndata.AnnData(encoder_counts,obs=pd.DataFrame(index=pd.Index(ids,name='sample_id')),
                         var=pd.DataFrame(index=pd.Index(vocabulary['symbols'],name='gene_symbol')))
    inferer._vci_conf.model.batch_size=args.batch_size
    from state.emb.data import create_dataloader
    np.random.seed(0);torch.manual_seed(0)
    loader=create_dataloader(inferer._vci_conf,workers=1,adata=adata,adata_name='gse220605',shape_dict={'gse220605':adata.shape},
        shuffle=False,protein_embeds=inferer.protein_embeds,precision=torch.bfloat16,gene_column='gene_symbol')
    arrays=[];input_ids=[];input_weights=[];input_masks=[];position=0;torch.cuda.synchronize();encode_started=perf_counter()
    for batch in loader:
        index=batch[3].numpy()
        np.testing.assert_array_equal(index,np.arange(position,position+len(index)))
        if args.save_native_inputs:
            input_ids.append(batch[0].cpu().numpy().astype(np.int32));input_weights.append(batch[7].cpu().float().numpy())
            input_masks.append(batch[5].cpu().numpy().astype(bool))
        cell,dataset=next(inferer.encode([batch]));array=np.concatenate([cell,dataset],axis=1).astype(np.float32)
        if not np.isfinite(array).all():raise ValueError('Finite native embeddings required')
        arrays.append(array);position+=len(array)
    torch.cuda.synchronize();seconds=perf_counter()-encode_started;values=np.concatenate(arrays)
    cell_width=int(inferer.model.cfg.model.output_dim);dataset_width=int(inferer.model.z_dim_ds)
    if values.shape!=(42,cell_width+dataset_width):raise ValueError('Exact native measured/pure pool output shape required')
    np.savez_compressed(output/'embeddings.npz',embeddings=values[:36],cell_ids=data['sample_ids'],pooled_embeddings=values[36:],pooled_ids=np.asarray(plan['component_order']))
    (output/'loading.json').write_text(json.dumps(loading,indent=2))
    files=['embeddings.npz','vocabulary.npz','loading.json']
    if args.save_native_inputs:
        np.savez_compressed(output/'native_inputs.npz',token_ids=np.concatenate(input_ids)[:36],weights=np.concatenate(input_weights)[:36],
                            masks=np.concatenate(input_masks)[:36],cell_ids=data['sample_ids'],protein_rows=np.asarray(loading['protein_rows']))
        files.append('native_inputs.npz')
    done={**config,'config_sha256':sha256_file(output/'config.json'),'artifacts':{n:{'size':(output/n).stat().st_size,'sha256':sha256_file(output/n)} for n in files},
        'layout':{'cell':cell_width,'dataset':dataset_width},'native_pad_length':int(inferer.model.cfg.dataset.pad_length),
        'coverage':coverage,'input_record':input_record,'encoding_seconds':seconds,'total_seconds':perf_counter()-started,
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0)}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
