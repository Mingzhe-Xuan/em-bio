"""Slurm-only sampled finite-pool pilot, with immutable protocol and failures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from emfm.models.cell_pool import DiscreteCellLoads
from emfm.evaluation.cell_pool.simulation import sample_pairs, repeated_row_weights
from emfm.evaluation.cell_pool.pilot import fit_variant, evaluate_fitted


def atomic_json(path, value):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/cell-pool-finite-pilot-v1.json'))
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--expected-source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Sampled cross-case pilots require Slurm')
    if os.environ['EMFM_JOB_SOURCE_COMMIT'] != args.expected_source:
        raise ValueError('Exact submitted scientific source required')
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.data.download import sha256_file
    started = perf_counter()
    payload = args.config.read_bytes()
    config = json.loads(payload)
    if config['pool_size'] != 2 or np.asarray(config['reference']).shape != (2, 2):
        raise ValueError('This frozen pilot currently requires two types, two genes, two cells')
    if config['options']['em']['log_yield_bound'] != config['options']['direct']['log_yield_bound']:
        raise ValueError('Matched EM/direct log-yield boxes required')
    variants = config['variants']
    if len({v['id'] for v in variants}) != len(variants):
        raise ValueError('Unique branch IDs required')
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'cell-pool-finite', args.run_id,
                           estimated_output_bytes=16*1024**2, scratch_bytes=64*1024**2)
    recipe = {'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT'], 'job_id': os.environ['SLURM_JOB_ID'],
              'config_sha256': hashlib.sha256(payload).hexdigest(), 'protocol': config, 'storage': storage}
    atomic_json(output/'config.json', recipe)
    phi = np.asarray(config['reference'])
    loads = DiscreteCellLoads(**config['load_distribution'])
    loads.validate(2)
    design = [(pop, depth, number, replicate)
              for pop in config['populations'] for depth in config['depths']
              for number in config['training_pool_numbers'] for replicate in range(config['replicates'])]
    seeds = np.random.SeedSequence(config['seed']).spawn(2*len(design))
    rows, dataset_receipts = [], []
    for index, (population, depth, number, replicate) in enumerate(design):
        omega = population['type_count_probabilities']
        truth = omega[2]+omega[1]/2
        train = sample_pairs(np.random.default_rng(seeds[2*index]), number, depth, phi,
                             config['mean_relative_yields'], omega, loads)
        query = sample_pairs(np.random.default_rng(seeds[2*index+1]), config['query_pool_number'], depth,
                             phi, config['mean_relative_yields'], omega, loads)
        name = f'dataset-{index:03d}.npz'
        np.savez_compressed(output/name, training_counts=train.counts, query_counts=query.counts,
                            training_type_counts=train.type_counts, query_type_counts=query.type_counts,
                            training_cell_types=train.cell_types, query_cell_types=query.cell_types,
                            training_cell_rna_loads=train.cell_rna_loads, query_cell_rna_loads=query.cell_rna_loads)
        dataset = {'dataset_index': index, 'population': population['id'], 'depth': depth,
                   'training_pool_number': number, 'replicate': replicate,
                   'true_A_cell_fraction': truth,
                   'empirical_training_A_cell_fraction': float(train.type_counts[:, 0].mean()/2),
                   'training_seed_spawn_key': list(seeds[2*index].spawn_key),
                   'query_seed_spawn_key': list(seeds[2*index+1].spawn_key), 'artifact': name}
        dataset_receipts.append(dataset)
        counts, weights = repeated_row_weights(train.counts, compress=config['compress_duplicate_rows'])
        for variant in variants:
            row_started = perf_counter()
            try:
                fitted = fit_variant(counts, phi, loads, variant, config['options'], weights=weights)
                row = evaluate_fitted(fitted, query.counts, phi, loads, truth)
            except Exception as exc:
                row = {'variant': variant['id'], 'status': 'exception', 'metrics': None,
                       'exception_type': type(exc).__name__, 'exception': str(exc),
                       'traceback': traceback.format_exc(), 'seconds': perf_counter()-row_started}
            row.update(dataset)
            rows.append(row)
            atomic_json(output/'pilot.json', {**recipe, 'pipeline_complete': False,
                                              'datasets': dataset_receipts, 'all_rows': rows})
            print(json.dumps({'dataset': index, 'variant': variant['id'], 'status': row['status'],
                              'metrics': row['metrics'], 'seconds': row['seconds']}, allow_nan=False), flush=True)
    atomic_json(output/'pilot.json', {**recipe, 'pipeline_complete': True,
                                      'datasets': dataset_receipts, 'all_rows': rows})
    names = ['config.json', 'pilot.json']+[r['artifact'] for r in dataset_receipts]
    complete = {**recipe, 'seconds': perf_counter()-started, 'rows': len(rows),
                'datasets': len(dataset_receipts),
                'status_counts': {key: sum(r['status'] == key for r in rows) for key in sorted({r['status'] for r in rows})},
                'artifacts': {name: {'size': (output/name).stat().st_size, 'sha256': sha256_file(output/name)}
                              for name in names}}
    atomic_json(output/'completed.json', complete)
    print(json.dumps({'complete': True, 'output': str(output), 'rows': len(rows)}), flush=True)


if __name__ == '__main__':
    main()
