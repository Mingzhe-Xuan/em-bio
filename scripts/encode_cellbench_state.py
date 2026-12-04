"""Cache native State encodings for measured CellBench wells and training references."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=Path('configs/cellbench-counts-pilot-v1.json'))
    parser.add_argument('--comparison',type=Path,default=Path('configs/cellbench-state-pilot-v1.json'))
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--model-dir',type=Path,default=Path('models/state-se600m'))
    parser.add_argument('--asset-manifest',type=Path,default=Path('configs/state-se600m-assets.json'))
    parser.add_argument('--state-source',type=Path,default=Path('cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src'))
    parser.add_argument('--dictionary-archive-directory',type=Path,default=Path('cache/foundation-source-archives'))
    parser.add_argument('--dictionary-manifest',type=Path,default=Path('configs/geneformer-native-source.json'))
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--save-native-inputs',action='store_true',help='Save actual post-collation IDs/BF16 weights for a separate information control')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real mixture encoding requires Slurm')
    if Path(args.run_id).name != args.run_id or args.run_id in ('.','..') or args.batch_size < 1:
        parser.error('Basename run ID and positive batch budget required')
    import anndata
    import numpy as np
    import pandas as pd
    from scipy import sparse
    import torch
    from emfm.data.cellbench import COMPONENTS
    from emfm.data.cellbench_task import load_cellbench_cache,split_cellbench_records
    from emfm.data.cellbench_embedding import load_symbol_dictionary,align_native_symbols
    from emfm.data.download import sha256_file
    from emfm.data.state_input import prepare_native_state_counts
    from emfm.models.state_embedding import load_state_embedding

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one allocated CUDA device required')
    started = perf_counter();plan = json.loads(args.protocol.read_text());comparison = json.loads(args.comparison.read_text())
    if plan['component_order'] != list(COMPONENTS) or comparison['counts_protocol'] != str(args.protocol):
        raise ValueError('Frozen comparison and component protocol must agree')
    data,source_config,source_done = load_cellbench_cache(plan['cache_directory'],plan['cache_config_sha256'])
    if source_config['author_git_commit'] != plan['source_design']['author_commit']:
        raise ValueError('Exact audited source revision required')
    symbols_dictionary,dictionary_record = load_symbol_dictionary(args.dictionary_archive_directory,args.dictionary_manifest)
    output = Path('runs/deconvolution')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    commit = os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(schema_version=1,commit=commit,job_id=os.environ['SLURM_JOB_ID'],
        protocol_sha256=sha256_file(args.protocol),comparison_sha256=sha256_file(args.comparison),
        source_cache_config_sha256=source_done['config_sha256'],dictionary=dictionary_record,
        scope=comparison['scope'])
    (output/'config.json').write_text(json.dumps(config,indent=2))
    torch.cuda.reset_peak_memory_stats();inferer,loading = load_state_embedding(args.model_dir,args.state_source,args.asset_manifest)
    if loading['repository'] not in comparison['models']:
        raise ValueError('Model outside frozen comparison')
    (output/'loading.json').write_text(json.dumps(loading,indent=2))
    aligned = {};coverage = {};vocabularies = {};global_ids = [];pooled_ids = [];pool_blocks = []
    for tech in plan['platforms']:
        item = data[tech]
        matrix,symbols,record = align_native_symbols(item['counts'],item['gene_ids'],symbols_dictionary,inferer.protein_embeds)
        aligned[tech] = (matrix,symbols);folder = output/tech;folder.mkdir()
        np.savez_compressed(folder/'vocabulary.npz',symbols=symbols,source_gene_ids=record['source_gene_ids'],
            source_gene_to_feature=record['source_gene_to_feature'],visible_mask=record['visible_mask'])
        coverage[tech] = {'source_genes':len(item['gene_ids']),'visible_source_genes':int(record['visible_mask'].sum()),
            'native_symbols':len(symbols),'ambiguous_gene_ids':record['ambiguous_gene_ids'],
            'well_umi_fraction_min_median_max':np.quantile(record['mapped_library_fraction_per_well'],[0,.5,1]).tolist(),
            'mapping_policy':record['policy']}
        global_ids.extend(tech+':'+r['cell_id'] for r in item['records'])
    common_symbols = np.asarray(sorted(set().union(*(set(x[1]) for x in aligned.values()))),dtype=str)
    columns = {s:i for i,s in enumerate(common_symbols)};blocks = []
    for tech in plan['platforms']:
        matrix,symbols = aligned[tech]
        transform = sparse.csr_matrix((np.ones(len(symbols),dtype=np.int64),
            (np.arange(len(symbols)),[columns[s] for s in symbols])),shape=(len(symbols),len(columns)))
        counts = (matrix@transform).tocsr();blocks.append(counts);item = data[tech]
        for amount in plan['held_amounts_pg']:
            fold = split_cellbench_records(item['records'],item['fractions'],amount,plan['split'])
            if not fold['eligible']:
                raise ValueError('All frozen folds must remain eligible')
            for k,component in enumerate(COMPONENTS):
                refs = fold['roles']['reference'];rows = refs[fold['pure_components'][refs] == k]
                pool_blocks.append(sparse.csr_matrix(counts[rows].sum(axis=0)))
                pooled_ids.append(tech+'_heldpg_'+str(amount).replace('.','p')+':'+component)
    source_wells = len(global_ids);all_ids = global_ids+pooled_ids
    raw_counts = sparse.vstack(blocks+pool_blocks,format='csr')
    encoder_counts,input_record = prepare_native_state_counts(raw_counts,'log1p')
    adata = anndata.AnnData(encoder_counts,
        obs=pd.DataFrame(index=pd.Index(all_ids,name='sample_id')),
        var=pd.DataFrame(index=pd.Index(common_symbols,name='gene_symbol')))
    inferer._vci_conf.model.batch_size = args.batch_size
    from state.emb.data import create_dataloader
    np.random.seed(0);torch.manual_seed(0)
    loader = create_dataloader(inferer._vci_conf,workers=1,adata=adata,adata_name='cellbench',
        shape_dict={'cellbench':adata.shape},shuffle=False,protein_embeds=inferer.protein_embeds,
        precision=torch.bfloat16,gene_column='gene_symbol')
    width = int(inferer.model.cfg.model.output_dim)+int(inferer.model.z_dim_ds)
    arrays = [];input_ids=[];input_weights=[];input_masks=[];position = 0;torch.cuda.synchronize();encode_started = perf_counter()
    for batch in loader:
        indices = batch[3].numpy()
        if not np.array_equal(indices,np.arange(position,position+len(indices))):
            raise ValueError('Native encoder changed source well order')
        if args.save_native_inputs:
            input_ids.append(batch[0].cpu().numpy().astype(np.int32));input_weights.append(batch[7].cpu().float().numpy())
            input_masks.append(batch[5].cpu().numpy().astype(bool))
        embedding,dataset_embedding = next(inferer.encode([batch]))
        values = np.concatenate([embedding,dataset_embedding],axis=1).astype(np.float32)
        if not np.isfinite(values).all() or values.shape[1] != width:
            raise ValueError('Native embedding output contract failed')
        arrays.append(values);position += len(values)
        if position <= args.batch_size or position % 128 == 0 or position == len(all_ids):
            print(f'encoded_wells_and_references={position}/{len(all_ids)}',flush=True)
    torch.cuda.synchronize();encoding_seconds = perf_counter()-encode_started
    values = np.concatenate(arrays)
    if values.shape != (len(all_ids),width):
        raise ValueError('Exact complete encoding required')
    np.savez_compressed(output/'embeddings.npz',embeddings=values[:source_wells],
        cell_ids=np.asarray(global_ids,dtype=str),pooled_embeddings=values[source_wells:],
        pooled_ids=np.asarray(pooled_ids,dtype=str))
    files = ['embeddings.npz','loading.json']+[tech+'/vocabulary.npz' for tech in plan['platforms']]
    if args.save_native_inputs:
        np.savez_compressed(output/'native_inputs.npz',token_ids=np.concatenate(input_ids)[:source_wells],
            weights=np.concatenate(input_weights)[:source_wells],masks=np.concatenate(input_masks)[:source_wells],
            cell_ids=np.asarray(global_ids),protein_rows=np.asarray(loading['protein_rows']))
        files.append('native_inputs.npz')
    artifacts = {name:{'size':(output/name).stat().st_size,'sha256':sha256_file(output/name)} for name in files}
    done = {'schema_version':1,'commit':commit,'job_id':os.environ['SLURM_JOB_ID'],
        'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,
        'source_wells':source_wells,'pooled_training_references':len(pooled_ids),'embedding_dimensions':width,
        'coverage':coverage,'input_format':input_record,'encoding_seconds':encoding_seconds,
        'total_seconds':perf_counter()-started,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'gpu':torch.cuda.get_device_name(0),'scope':comparison['scope']}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__ == '__main__':main()
