"""Slurm-only three-time pilot with an information-matched constrained control."""
import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/lineage-temporal-finite-v1.json'))
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--expected-source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual finite datasets require Slurm')
    if args.expected_source != os.environ['EMFM_JOB_SOURCE_COMMIT']:
        raise ValueError('Exact submitted source required')
    import numpy as np
    from simulation import mean_generator, simulate_serial
    from emfm.models.lineage_operator import OperatorSettings, fit_clone_operator, fit_pair_operator
    from emfm.models.lineage_operator.scaling_invariant import two_lag_scaling_gap
    from emfm.models.lineage_temporal import fit_temporal_moment_control
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started = perf_counter(); plan = json.loads(args.plan.read_text())
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'lineage-temporal-finite', args.run_id,
                         estimated_output_bytes=128*1024**2, scratch_bytes=128*1024**2)
    record = {'source_commit': args.expected_source, 'job_id': os.environ['SLURM_JOB_ID'],
              'protocol': plan, 'protocol_sha256': sha256_file(args.plan), 'storage': storage,
              'versions': {p: version(p) for p in ('numpy', 'scipy')}, 'biological_validation': False}
    (output/'config.json').write_text(json.dumps(record, indent=2, allow_nan=False))
    rows = []; datasets = []; index = 0
    lags = [plan['intervals'][0], sum(plan['intervals'])]
    with (output/'attempts.jsonl').open('w') as stream:
        for case in plan['cases']:
            A = mean_generator(case['rates'])
            truth_gap = float(np.ptp(np.linalg.eigvals(A).real)) if 'second_interval_rates' not in case else None
            for clones in plan['clone_counts']:
                for rep in range(plan['replicates']):
                    seed = plan['seed']+index; index += 1
                    dataset_id = case['id']+'-n'+str(clones)+'-r'+str(rep)
                    tick = perf_counter(); arrays, diagnostic = simulate_serial(clones, case, plan, seed)
                    simulation_seconds = perf_counter()-tick
                    np.savez_compressed(output/(dataset_id+'.npz'), **arrays)
                    datasets.append({'dataset_id': dataset_id, 'seed': seed, 'simulation_seconds': simulation_seconds, **diagnostic})
                    for method in plan['methods']:
                        settings = OperatorSettings(self_pair_correction=method['self_pair_correction'],
                            clone_selection=method['clone_selection'], capture_model='fixed_type_bias_times_time_scalar')
                        tick = perf_counter()
                        pairs = [fit_clone_operator(arrays['observed_0'], arrays['observed_'+str(i+1)], lags[i], settings=settings)
                                 for i in range(2)]
                        pair_seconds = perf_counter()-tick
                        available = all('observable_operator' in pair for pair in pairs)
                        readouts = {}
                        readouts['first_lag_spectrum'] = {'status': pairs[0]['status'], 'spectral_gap': pairs[0]['spectral_gap']}
                        tick = perf_counter()
                        readouts['two_lag_invariant'] = (two_lag_scaling_gap(pairs[0]['observable_operator'], pairs[1]['observable_operator'], *lags)
                            if available else {'status': 'operator_unavailable', 'spectral_gap': None})
                        invariant_seconds = perf_counter()-tick
                        tick = perf_counter()
                        readouts['full_operator_moment_control'] = (fit_temporal_moment_control([p['observable_operator'] for p in pairs], lags)
                            if available else {'status': 'operator_unavailable', 'spectral_gap': None})
                        control_seconds = perf_counter()-tick
                        if 'observable_operator' in pairs[0]:
                            known_capture = np.diag(1/np.asarray(case['capture'][1]))@np.asarray(pairs[0]['observable_operator'])@np.diag(case['capture'][0])
                            oracle = fit_pair_operator(np.eye(2), known_capture, lags[0])
                            readouts['known_capture_oracle_spectrum'] = {'status': oracle['status'], 'spectral_gap': oracle['spectral_gap']}
                        else:
                            readouts['known_capture_oracle_spectrum'] = {'status': 'operator_unavailable', 'spectral_gap': None}
                        for name, value in readouts.items():
                            value['valid_model_scope'] = (truth_gap is not None and (case['constant_bidirectional_model_valid'] or
                                name in ('first_lag_spectrum', 'known_capture_oracle_spectrum')))
                            value['absolute_error'] = (abs(value['spectral_gap']-truth_gap)
                                if value['spectral_gap'] is not None and value['valid_model_scope'] else None)
                        row = {'dataset_id': dataset_id, 'case': case['id'], 'clones': clones, 'replicate': rep,
                               'seed': seed, 'method': method['id'], 'truth_gap': truth_gap,
                               'constant_bidirectional_model_valid': case['constant_bidirectional_model_valid'],
                               'first_interval_generator': A.tolist(), 'operator_pairs': pairs, 'readouts': readouts,
                               'pair_seconds': pair_seconds, 'invariant_seconds': invariant_seconds, 'control_seconds': control_seconds}
                        rows.append(row); stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()
                    print(json.dumps({'dataset': dataset_id, 'methods': len(plan['methods']), 'simulation_seconds': simulation_seconds}), flush=True)
    (output/'datasets.json').write_text(json.dumps(datasets, indent=2, allow_nan=False))
    grouped = defaultdict(list)
    for row in rows:grouped[(row['case'], row['clones'], row['method'])].append(row)
    groups = []
    for (case, clones, method), group in grouped.items():
        summary = {'case': case, 'clones': clones, 'method': method, 'attempts': len(group), 'readouts': {}}
        for name in plan['readouts']:
            values = [row['readouts'][name] for row in group]
            errors = [v['absolute_error'] for v in values if v['absolute_error'] is not None]
            summary['readouts'][name] = {'statuses': dict(Counter(v['status'] for v in values)),
                'numeric_successes': sum(v['spectral_gap'] is not None for v in values), 'scored_successes': len(errors),
                'errors_valid_only': errors, 'mean_absolute_error_valid_only': float(np.mean(errors)) if errors else None}
        summary['median_control_seconds'] = float(np.median([r['control_seconds'] for r in group]))
        summary['median_invariant_seconds'] = float(np.median([r['invariant_seconds'] for r in group]))
        groups.append(summary)
    result = {'datasets': len(datasets), 'attempts': len(rows), 'readout_attempts': len(rows)*len(plan['readouts']),
              'groups': groups, 'biological_validation': False, 'uncertainty_coverage_established': False,
              'method_novelty_established': False, 'oracle_uses_extra_information': True}
    (output/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    completed = {**record, 'complete': True, 'seconds': perf_counter()-started,
                 'attempts': len(rows), 'readout_attempts': result['readout_attempts'], 'datasets': len(datasets),
                 'artifacts': {p.name: {'size': p.stat().st_size, 'sha256': sha256_file(p)}
                               for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed, indent=2, allow_nan=False))
    print(json.dumps({'complete': True, 'output': str(output), 'attempts': len(rows), 'seconds': completed['seconds']}), flush=True)


if __name__ == '__main__': main()
