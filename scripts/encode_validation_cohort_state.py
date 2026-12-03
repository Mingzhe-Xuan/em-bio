"""Cache native frozen SE-600M representations for an independently verified cohort."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort-dir', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--model-dir', type=Path, default=Path('models/state-se600m'))
    parser.add_argument('--asset-manifest', type=Path, default=Path('configs/state-se600m-assets.json'))
    parser.add_argument('--state-source', type=Path, default=Path(
        'cache/foundation-source/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src'))
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-cells', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--input-representation', choices=('raw', 'log1p'), default='log1p')
    parser.add_argument('--gene-policy', choices=('all-human', 'native-vocabulary'), default='all-human')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real frozen encoding requires a Slurm GPU allocation')
    if Path(args.run_id).name != args.run_id or args.run_id in ('.', '..'):
        parser.error('run-id must be a directory basename')
    if args.batch_size < 1 or args.max_cells is not None and args.max_cells < 1:
        parser.error('Positive batch/cell budgets required')
    import anndata
    import numpy as np
    import pandas as pd
    import torch
    from emfm.data.download import sha256_file
    from emfm.data.external_cohort import load_prepared_cohort
    from emfm.data.state_input import prepare_native_state_counts
    from emfm.models.state_embedding import load_state_embedding

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one allocated CUDA device required')
    started = time.perf_counter()
    commit = os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    counts, genes, records, cohort_config, cohort_done = load_prepared_cohort(args.cohort_dir)
    source_cells = len(records)
    if args.max_cells is not None:
        records = records[:args.max_cells]
        counts = counts[:len(records)]
    output = Path('runs/state') / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(schema_version=1, commit=commit, job_id=os.environ['SLURM_JOB_ID'],
                  cohort_commit=cohort_done['commit'], cohort_config_sha256=cohort_done['config_sha256'],
                  data_sha256=cohort_done['matrix_observed_sha256'], expected_width=2058,
                  scope='Partial integration encoding only' if args.max_cells is not None else
                  'Full native frozen encoding only; no perturbation predictions or task fitting')
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    torch.cuda.reset_peak_memory_stats()
    inferer, loading = load_state_embedding(args.model_dir, args.state_source, args.asset_manifest)
    width = int(inferer.model.cfg.model.output_dim) + int(inferer.model.z_dim_ds)
    if loading['repository'] != 'arcinstitute/SE-600M' or width != 2058:
        raise ValueError('This paired-predictor cache requires the native SE-600M/2058 contract')
    (output / 'loading.json').write_text(json.dumps(loading, indent=2))
    symbols = genes['symbols']
    mapped = np.asarray([symbol in inferer.protein_embeds for symbol in symbols], dtype=bool)
    if not mapped.any():
        raise ValueError('No exact native protein-vocabulary matches')
    visible_umis = np.asarray(counts[:, mapped].sum(axis=1, dtype=np.float64)).ravel()
    if np.any(visible_umis <= 0):
        raise ValueError('Some cohort cells have no native-vocabulary RNA; review shared input support before encoding')
    coverage = {}
    for line in sorted({r['cell_line'] for r in records}):
        rows = np.asarray([i for i, record in enumerate(records) if record['cell_line'] == line])
        total = float(counts[rows].sum(dtype=np.float64))
        matched = float(counts[rows][:, mapped].sum(dtype=np.float64))
        coverage[line] = {'encoded_cells': len(rows), 'human_umis': total,
                          'exact_mapped_umis': matched, 'exact_mapped_umi_fraction': matched / total}
    input_mask = mapped if args.gene_policy == 'native-vocabulary' else np.ones(len(symbols), dtype=bool)
    encoder_counts, input_format = prepare_native_state_counts(counts[:, input_mask], args.input_representation)
    adata = anndata.AnnData(encoder_counts,
        obs=pd.DataFrame(index=pd.Index([r['cell_id'] for r in records], name='cell_id')),
        var=pd.DataFrame(index=pd.Index(symbols[input_mask], name='gene_symbol')))
    inferer._vci_conf.model.batch_size = args.batch_size
    from state.emb.data import create_dataloader
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    loader = create_dataloader(inferer._vci_conf, workers=1, adata=adata, adata_name='sciplex3_panel',
        shape_dict={'sciplex3_panel': adata.shape}, shuffle=False, protein_embeds=inferer.protein_embeds,
        precision=torch.bfloat16, gene_column='gene_symbol')
    arrays, position = [], 0
    torch.cuda.synchronize()
    encode_started = time.perf_counter()
    for batch in loader:
        indices = batch[3].numpy()
        if not np.array_equal(indices, np.arange(position, position + len(indices))):
            raise ValueError('Native encoder changed source cell order')
        embedding, dataset_embedding = next(inferer.encode([batch]))
        values = np.concatenate([embedding, dataset_embedding], axis=1).astype(np.float32)
        if not np.isfinite(values).all() or values.shape[1] != width:
            raise ValueError('Native representation output contract failed')
        arrays.append(values); position += len(values)
        if position <= args.batch_size or position % 256 == 0 or position == len(records):
            print(f'encoded_cells={position}/{len(records)}', flush=True)
    torch.cuda.synchronize()
    encoding_seconds = time.perf_counter() - encode_started
    embeddings = np.concatenate(arrays)
    if embeddings.shape != (len(records), width):
        raise ValueError('Encoded cohort dimensions differ')
    np.savez_compressed(output / 'embeddings.npz', embeddings=embeddings,
        original_row_indices=np.asarray([r['h5ad_row'] for r in records], dtype=np.int64),
        cell_ids=np.asarray([r['cell_id'] for r in records], dtype=str))
    np.savez_compressed(output / 'vocabulary.npz', source_symbols=symbols, mapped_mask=mapped,
                        input_mask=input_mask, mapped_original_var_indices=genes['original_var_indices'][mapped])
    artifacts = {name: {'size': (output / name).stat().st_size, 'sha256': sha256_file(output / name)}
                 for name in ('embeddings.npz', 'vocabulary.npz')}
    result = {'schema_version': 1, 'commit': commit, 'job_id': os.environ['SLURM_JOB_ID'],
              'config_sha256': sha256_file(output / 'config.json'),
              'loading_sha256': sha256_file(output / 'loading.json'), 'cells': len(records),
              'source_cohort_cells': source_cells, 'embedding_dimensions': width,
              'partial_integration_only': args.max_cells is not None,
              'source_human_genes': len(symbols), 'exact_mapped_genes': int(mapped.sum()),
              'input_genes': int(input_mask.sum()), 'input_gene_policy': args.gene_policy,
              'input_format': input_format,
              'coverage_by_cell_line': coverage, 'artifacts': artifacts,
              'encoding_seconds': encoding_seconds, 'total_seconds': time.perf_counter() - started,
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'gpu': torch.cuda.get_device_name(0), 'native_preprocessing': True,
              'reviewed_aliases_applied': False, 'scope': config['scope']}
    (output / 'completed.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
