"""Slurm-only unmodified native State representations for original clinical RNA."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    started=perf_counter();p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/clinical-native-inputs-v1.json'))
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--asset-manifest',type=Path,required=True)
    p.add_argument('--state-source',type=Path,default=Path('cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src'))
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--batch-size',type=int,default=8);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real clinical native State encoding requires Slurm')
    if args.batch_size<1:p.error('Positive native batch size required')
    import anndata
    import numpy as np
    import pandas as pd
    import torch
    from emfm.data.download import sha256_file
    from emfm.data.clinical_native import clinical_native_blocks,align_clinical_state_blocks
    from emfm.data.cellbench_embedding import load_symbol_dictionary
    from emfm.data.state_input import prepare_native_state_counts
    from emfm.models.state_embedding import load_state_embedding
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated CUDA GPU required')
    blocks,source=clinical_native_blocks(args.plan)
    mapping,dictionary=load_symbol_dictionary('cache/foundation-source-archives','configs/geneformer-native-source.json')
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'clinical-state-embeddings',args.run_id,estimated_output_bytes=128*1024**2)
    torch.cuda.reset_peak_memory_stats();inferer,loading=load_state_embedding(args.model_dir,args.state_source,args.asset_manifest)
    raw,axes,vocabularies,coverage=align_clinical_state_blocks(blocks,mapping,inferer.protein_embeds)
    encoder_counts,input_record=prepare_native_state_counts(raw,'raw')
    if input_record['raw_heuristic_ambiguous_cells']:raise ValueError('Unambiguous original raw native State count branch required')
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'dataset':'morandini-raw-flow-observables','native_input_plan':str(args.plan),'native_input_plan_sha256':sha256_file(args.plan),
        'source':source,'model_dir':str(args.model_dir),'asset_manifest':str(args.asset_manifest),
        'asset_manifest_sha256':sha256_file(args.asset_manifest),'dictionary':dictionary,'persistent_storage':storage,
        'batch_size':args.batch_size,'scope':'Strict original native label-free State encoding of complete clinical RNA/reference rows; no assay labels or task prediction.'}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    for name,vocabulary in vocabularies.items():
        folder=output/name;folder.mkdir();np.savez_compressed(folder/'vocabulary.npz',**vocabulary)
    adata=anndata.AnnData(encoder_counts,obs=pd.DataFrame(index=pd.Index(axes['sample_ids'],name='sample_id')),
                         var=pd.DataFrame(index=pd.Index(axes['symbols'],name='gene_symbol')))
    inferer._vci_conf.model.batch_size=args.batch_size
    from state.emb.data import create_dataloader
    np.random.seed(0);torch.manual_seed(0)
    loader=create_dataloader(inferer._vci_conf,workers=1,adata=adata,adata_name='clinical-flow',shape_dict={'clinical-flow':adata.shape},
        shuffle=False,protein_embeds=inferer.protein_embeds,precision=torch.bfloat16,gene_column='gene_symbol')
    arrays=[];tokens=[];weights=[];masks=[];position=0;torch.cuda.synchronize();encode_started=perf_counter()
    for batch in loader:
        index=batch[3].numpy();np.testing.assert_array_equal(index,np.arange(position,position+len(index)))
        tokens.append(batch[0].cpu().numpy().astype(np.int32));weights.append(batch[7].cpu().float().numpy());masks.append(batch[5].cpu().numpy().astype(bool))
        cell,dataset=next(inferer.encode([batch]));array=np.concatenate([cell,dataset],axis=1).astype(np.float32)
        if not np.isfinite(array).all():raise ValueError('Every original native clinical embedding must be finite')
        arrays.append(array);position+=len(array)
    torch.cuda.synchronize();encoding_seconds=perf_counter()-encode_started
    values=np.concatenate(arrays);cell_width=int(inferer.model.cfg.model.output_dim);dataset_width=int(inferer.model.z_dim_ds)
    if values.shape!=(len(axes['sample_ids']),cell_width+dataset_width):raise ValueError('Complete measured/individual/pool native rows required')
    np.savez_compressed(output/'embeddings.npz',embeddings=values)
    np.savez_compressed(output/'axes.npz',**axes)
    np.savez_compressed(output/'native_inputs.npz',token_ids=np.concatenate(tokens),weights=np.concatenate(weights),masks=np.concatenate(masks),
                        sample_ids=axes['sample_ids'],protein_rows=np.asarray(loading['protein_rows']))
    (output/'loading.json').write_text(json.dumps(loading,indent=2))
    artifacts={p.relative_to(output).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.rglob('*') if p.is_file() and p.name!='config.json'}
    if sum(a['size'] for a in artifacts.values())>128*1024**2:raise ValueError('Clinical native State cache exceeds reserved payload')
    complete={**config,'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'layout':{'cell':cell_width,'dataset':dataset_width},
        'native_pad_length':int(inferer.model.cfg.dataset.pad_length),'coverage':coverage,'input_record':input_record,
        'encoding_seconds':encoding_seconds,'total_seconds':perf_counter()-started,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'gpu':torch.cuda.get_device_name(0),'measured_samples':int(np.sum(axes['kinds']=='measured')),
        'individual_reference_samples':int(np.sum(axes['kinds']=='reference-individual')),'pure_reference_pools':int(np.sum(axes['kinds']=='reference-pooled'))}
    (output/'completed.json').write_text(json.dumps(complete,indent=2));print(json.dumps({'output':str(output),'complete':True,'encoding_seconds':encoding_seconds}),flush=True)


if __name__=='__main__':main()
