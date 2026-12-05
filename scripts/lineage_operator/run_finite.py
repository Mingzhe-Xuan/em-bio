"""Slurm-only finite clone experiment, preserving every attempted method and failure."""
import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/lineage-operator-finite-v1.json'))
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--expected-source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Finite dataset batches require Slurm')
    if args.expected_source != os.environ['EMFM_JOB_SOURCE_COMMIT']:
        raise ValueError('Exact submitted source required')
    import numpy as np
    from simulation import simulate_observed_clones
    from emfm.models.lineage_operator import OperatorSettings, fit_clone_operator
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started = perf_counter(); plan = json.loads(args.plan.read_text())
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'lineage-operator-finite', args.run_id,
                         estimated_output_bytes=128*1024**2, scratch_bytes=128*1024**2)
    record = {'source_commit': args.expected_source, 'job_id': os.environ['SLURM_JOB_ID'],
              'protocol': plan, 'protocol_sha256': sha256_file(args.plan), 'storage': storage,
              'versions': {p: version(p) for p in ('numpy', 'scipy')}, 'scope': 'Synthetic pilot, not biological validation'}
    (output/'config.json').write_text(json.dumps(record, indent=2, allow_nan=False))
    rows = []; datasets = []; dataset_index = 0
    with (output/'attempts.jsonl').open('w') as stream:
        for case in plan['cases']:
            for n_clones in plan['clone_counts']:
                for rep in range(plan['replicates']):
                    seed = plan['seed']+dataset_index; dataset_index += 1
                    dataset_id = case['id']+'-n'+str(n_clones)+'-r'+str(rep)
                    tick = perf_counter()
                    arrays, diagnostic = simulate_observed_clones(n_clones, case, plan, seed)
                    simulation_seconds = perf_counter()-tick
                    np.savez_compressed(output/(dataset_id+'.npz'), **arrays)
                    datasets.append({'dataset_id': dataset_id, 'seed': seed, 'clones': n_clones,
                                     'simulation_seconds': simulation_seconds, **diagnostic})
                    for method in plan['methods']:
                        settings = OperatorSettings(self_pair_correction=method['self_pair_correction'],
                            clone_selection=method['clone_selection'], capture_model=case['fit_capture_model'])
                        tick = perf_counter()
                        fit = fit_clone_operator(arrays['early'], arrays['late'], plan['delta'], settings=settings)
                        row = {'dataset_id': dataset_id, 'seed': seed, 'case': case['id'], 'clones': n_clones,
                               'replicate': rep, 'method': method['id'], 'fit_seconds': perf_counter()-tick,
                               'truth_gap': 2*plan['switch'], 'assumption_scope': case['assumption_scope'], **fit}
                        row['absolute_gap_error'] = (abs(row['spectral_gap']-row['truth_gap'])
                                                     if row['spectral_gap'] is not None else None)
                        rows.append(row); stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()
                    print(json.dumps({'dataset': dataset_id, 'methods': len(plan['methods']),
                                      'simulation_seconds': simulation_seconds}), flush=True)
    (output/'datasets.json').write_text(json.dumps(datasets, indent=2, allow_nan=False))
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['case'], row['clones'], row['method'])].append(row)
    summaries = []
    for (case, clones, method), group in grouped.items():
        valid = [r for r in group if r['status'] == 'ok_conditional']
        errors = [r['absolute_gap_error'] for r in valid]
        summaries.append({'case': case, 'clones': clones, 'method': method, 'attempts': len(group),
                          'valid': len(valid), 'statuses': dict(Counter(r['status'] for r in group)),
                          'mean_absolute_error_valid_only': float(np.mean(errors)) if errors else None,
                          'rmse_valid_only': float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                          'median_fit_seconds_all_attempts': float(np.median([r['fit_seconds'] for r in group])),
                          'errors_valid_only': errors})
    summary = {'attempts': len(rows), 'datasets': len(datasets), 'groups': summaries,
               'failure_count': sum(r['status'] != 'ok_conditional' for r in rows),
               'no_accuracy_claim_on_failed_or_unidentified_cases': True,
               'pilot_replicates_only': plan['replicates'], 'biological_truth_validated': False,
               'method_novelty_established': False}
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    completed = {**record, 'complete': True, 'seconds': perf_counter()-started,
                 'attempts': len(rows), 'datasets': len(datasets),
                 'artifacts': {p.name: {'size': p.stat().st_size, 'sha256': sha256_file(p)}
                               for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed, indent=2, allow_nan=False))
    print(json.dumps({'complete': True, 'output': str(output), 'attempts': len(rows),
                      'failures': summary['failure_count'], 'seconds': completed['seconds']}), flush=True)


if __name__ == '__main__':
    main()
