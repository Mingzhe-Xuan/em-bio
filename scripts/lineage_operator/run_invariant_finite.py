"""Slurm-only mixed-clone pilot for an optional capture-scaling readout."""
import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/lineage-operator-invariant-v1.json'))
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--expected-source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Finite dataset batches require Slurm')
    if args.expected_source != os.environ['EMFM_JOB_SOURCE_COMMIT']:
        raise ValueError('Exact submitted source required')
    import numpy as np
    from simulate_mixed import simulate_mixed_clones
    from emfm.models.lineage_operator import OperatorSettings, fit_clone_operator
    from emfm.models.lineage_operator.scaling_invariant import ScalingInvariantSettings, two_state_scaling_invariant
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started = perf_counter(); plan = json.loads(args.plan.read_text())
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'lineage-operator-invariant', args.run_id,
                         estimated_output_bytes=128*1024**2, scratch_bytes=128*1024**2)
    record = {'source_commit': args.expected_source, 'job_id': os.environ['SLURM_JOB_ID'],
              'protocol': plan, 'protocol_sha256': sha256_file(args.plan), 'storage': storage,
              'versions': {p: version(p) for p in ('numpy', 'scipy')},
              'scope': 'Synthetic mixed-clone pilot; equal generator diagonals known by construction only'}
    (output/'config.json').write_text(json.dumps(record, indent=2, allow_nan=False))
    rows = []; datasets = []; dataset_index = 0
    with (output/'attempts.jsonl').open('w') as stream:
        for case in plan['cases']:
            for n_clones in plan['clone_counts']:
                for rep in range(plan['replicates']):
                    seed = plan['seed']+dataset_index; dataset_index += 1
                    dataset_id = case['id']+'-n'+str(n_clones)+'-r'+str(rep)
                    tick = perf_counter(); arrays, diagnostic = simulate_mixed_clones(n_clones, case, plan, seed)
                    simulation_seconds = perf_counter()-tick
                    np.savez_compressed(output/(dataset_id+'.npz'), **arrays)
                    datasets.append({'dataset_id': dataset_id, 'seed': seed, 'clones': n_clones,
                                     'simulation_seconds': simulation_seconds, **diagnostic})
                    for method in plan['methods']:
                        settings = OperatorSettings(self_pair_correction=method['self_pair_correction'],
                            clone_selection=method['clone_selection'], capture_model='fixed_type_bias_times_time_scalar')
                        tick = perf_counter()
                        fit = fit_clone_operator(arrays['early'], arrays['late'], plan['delta'], settings=settings)
                        operator_seconds = perf_counter()-tick
                        tick = perf_counter()
                        invariant = (two_state_scaling_invariant(fit['observable_operator'], plan['delta'],
                            settings=ScalingInvariantSettings(plan['diagonal_structure_for_point_readout']))
                            if 'observable_operator' in fit else {'status': 'operator_unavailable',
                                'gap_if_equal_generator_diagonal': None, 'spectral_gap_lower_bound': None})
                        row = {'dataset_id': dataset_id, 'seed': seed, 'case': case['id'], 'clones': n_clones,
                               'replicate': rep, 'method': method['id'], 'truth_gap': 2*plan['switch'],
                               'operator_seconds': operator_seconds, 'invariant_seconds': perf_counter()-tick,
                               'ordinary_spectrum_identification_assumption_violated': 'drifting' in case['id'],
                               'operator_fit': fit, 'invariant': invariant}
                        for name, estimate in (('spectral', fit['spectral_gap']),
                                               ('invariant_equal_diagonal', invariant['gap_if_equal_generator_diagonal'])):
                            row[name+'_absolute_error'] = abs(estimate-row['truth_gap']) if estimate is not None else None
                        rows.append(row); stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()
                    print(json.dumps({'dataset': dataset_id, 'methods': len(plan['methods']),
                                      'simulation_seconds': simulation_seconds}), flush=True)
    (output/'datasets.json').write_text(json.dumps(datasets, indent=2, allow_nan=False))
    grouped = defaultdict(list)
    for row in rows:grouped[(row['case'], row['clones'], row['method'])].append(row)
    summaries = []
    for (case, clones, method), group in grouped.items():
        summary = {'case': case, 'clones': clones, 'method': method, 'attempts': len(group),
                   'operator_statuses': dict(Counter(r['operator_fit']['status'] for r in group)),
                   'invariant_statuses': dict(Counter(r['invariant']['status'] for r in group))}
        for name in ('spectral', 'invariant_equal_diagonal'):
            errors = [r[name+'_absolute_error'] for r in group if r[name+'_absolute_error'] is not None]
            summary[name] = {'valid': len(errors), 'errors_valid_only': errors,
                             'mean_absolute_error_valid_only': float(np.mean(errors)) if errors else None}
        summary['plug_in_bound_exceeds_truth_count'] = sum(
            r['invariant']['spectral_gap_lower_bound'] is not None and
            r['invariant']['spectral_gap_lower_bound'] > r['truth_gap'] for r in group)
        summary['median_operator_seconds_all_attempts'] = float(np.median([r['operator_seconds'] for r in group]))
        summary['median_invariant_seconds_all_attempts'] = float(np.median([r['invariant_seconds'] for r in group]))
        summaries.append(summary)
    result = {'attempts': len(rows), 'readout_attempts': 2*len(rows), 'datasets': len(datasets), 'groups': summaries,
              'finite_sample_confidence_coverage_established': False, 'biological_validation': False,
              'method_novelty_established': False, 'pilot_replicates_only': plan['replicates']}
    (output/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    completed = {**record, 'complete': True, 'seconds': perf_counter()-started,
                 'attempts': len(rows), 'readout_attempts': 2*len(rows), 'datasets': len(datasets),
                 'artifacts': {p.name: {'size': p.stat().st_size, 'sha256': sha256_file(p)}
                               for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed, indent=2, allow_nan=False))
    print(json.dumps({'complete': True, 'output': str(output), 'attempts': len(rows),
                      'seconds': completed['seconds']}), flush=True)


if __name__ == '__main__':
    main()
