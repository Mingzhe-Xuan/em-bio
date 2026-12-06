"""Optional Slurm-only obs audit through individually verified author byte parts."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/lineage-remote-metadata-v1.json'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--expected-source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual remote metadata access requires Slurm')
    if args.expected_source != os.environ['EMFM_JOB_SOURCE_COMMIT']:
        raise ValueError('Exact submitted source required')
    import fcntl
    import h5py
    import numpy as np
    import pandas as pd
    from emfm.data.download import curl_chunk, sha256_file
    from emfm.data.verified_range import VerifiedRangeReader, validate_manifest
    from emfm.data.verified_range.schema import required_obs_schema, requested_obs_columns
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lineage_inputs.inspect_inputs import _read_obs_column
    from lineage_external_acquisition.contract import expression_schema

    started = perf_counter()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    schema_scope = plan.get('schema_scope', 'full_structural')
    if schema_scope not in ('full_structural', 'required_obs_only'):
        raise ValueError('Explicit supported schema scope required')
    source = json.loads(Path(plan['source_protocol']).read_text())['sources'][plan['source']]
    asset = source['assets'][0]
    if args.manifest.is_symlink() or not args.manifest.is_file() or args.manifest.stat().st_size > 4 * 2**20:
        raise ValueError('Bounded unlinked manifest required')
    manifest = validate_manifest(args.manifest.read_bytes(), args.manifest_sha256, asset, plan['full_source_sha256'])
    if manifest['part_size'] != plan['part_size'] or plan['range_retries'] != 0:
        raise ValueError('Exact optional protocol required; no hidden retries')
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'lineage-remote-metadata', args.run_id,
                                           estimated_output_bytes=32 * 2**20, scratch_bytes=plan['max_new_bytes'])
    cache = args.storage_root / 'cache' / ('verified-parts-' + plan['full_source_sha256']) / str(plan['part_size'])
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    if any(p.is_symlink() for p in (cache, cache.parent, cache.parent.parent)):
        raise ValueError('Unlinked task cache required')
    record = {'source_commit': args.expected_source, 'job_id': os.environ['SLURM_JOB_ID'],
              'protocol': plan, 'protocol_sha256': sha256_file(args.plan), 'storage': storage,
              'manifest_sha256': args.manifest_sha256, 'full_source_sha256': plan['full_source_sha256'],
              'source_sha_is_first_observed_not_author_published': True, 'expression_values_read': False,
              'complete_target_file_adopted': False, 'raw_count_units_confirmed': False}
    (output / 'config.json').write_text(json.dumps(record, indent=2))
    fetch = lambda start, end, total: curl_chunk(asset['url'], start, end, total,
                proxy_url=plan['proxy_url'], max_time=plan['range_timeout_seconds'], retries=plan['range_retries'])
    lock_path = cache / '.view.lock'
    if lock_path.is_symlink():
        raise ValueError('Unlinked view lock required')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reader = VerifiedRangeReader(manifest, cache, fetch, max_new_bytes=plan['max_new_bytes'])
        try:
            with reader:
                with h5py.File(reader, 'r') as handle:
                    names = requested_obs_columns(source['columns'].values(), plan.get('additional_obs_columns', []))
                    schema = (required_obs_schema(handle, names) if schema_scope == 'required_obs_only'
                              else expression_schema(handle))
                    (output / 'schema.json').write_text(json.dumps(schema, indent=2))
                    if not all(name in handle['obs'] for name in names):
                        raise ValueError('Expected obs columns missing; schema retained')
                    metadata = pd.DataFrame({name: _read_obs_column(handle['obs'][name]) for name in names})
            if not 0 < len(metadata) <= 1_000_000:
                raise ValueError('Bounded nonempty obs table required')
            metadata.to_csv(output / 'metadata.csv.gz', index=False, compression='gzip')
            columns = source['columns']
            metadata[columns['time']] = pd.to_numeric(metadata[columns['time']], errors='raise')
            clone = metadata[columns['clone']]
            assigned = clone.notna() & ~clone.astype(str).isin(source['missing_clone_labels'])
            groups, pairs = [], []
            for key, frame in metadata.groupby([columns['experiment'], columns['condition']], observed=True, dropna=False):
                times = sorted(frame[columns['time']].unique())
                counts = {}
                for time in times:
                    sub = frame.loc[(frame[columns['time']] == time) & assigned.loc[frame.index]]
                    count = sub[columns['clone']].value_counts()
                    counts[time] = count
                    groups.append({'experiment': str(key[0]), 'condition': str(key[1]), 'time': float(time),
                                   'profiled_cells': int((frame[columns['time']] == time).sum()),
                                   'assigned_cells': len(sub), 'positive_clones': len(count),
                                   'singletons': int((count == 1).sum()), 'max_clone_size': int(count.max()) if len(count) else 0})
                for i, early in enumerate(times):
                    for late in times[i + 1:]:
                        for minimum in (1, 2):
                            eligible = counts[early].index[counts[early] >= minimum]
                            future = counts[late].reindex(eligible, fill_value=0)
                            pairs.append({'experiment': str(key[0]), 'condition': str(key[1]),
                                          'early_time': float(early), 'late_time': float(late), 'early_minimum': minimum,
                                          'eligible_early_clones': len(eligible), 'future_observed_zero': int((future == 0).sum()),
                                          'future_observed_positive': int((future > 0).sum())})
            summary = {'rows': len(metadata), 'columns': list(metadata.columns), 'cells_with_clone': int(assigned.sum()),
                       'unique_assigned_clones': int(clone[assigned].nunique()), 'groups': groups, 'pairs': pairs,
                       'missing_values': {name: int(metadata[name].isna().sum()) for name in names},
                       'unassigned_label_counts': dict(Counter(map(str, clone[~assigned]))),
                       'early_only_eligibility': True, 'no_minimum_clone_size_filter_applied_to_export': True,
                       'effective_capture_calibrated': False, 'all_seeded_well_catalog_verified': False,
                       'raw_count_units_confirmed': False, 'expression_values_read': False,
                       'complete_target_file_adopted': False}
            (output / 'audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
            if 'raw_assignment_audit' in plan:
                from emfm.data.lineage_catalog import audit_raw_assignment
                raw_audit = audit_raw_assignment(metadata, **plan['raw_assignment_audit'])
                (output / 'raw-assignment.json').write_text(json.dumps(raw_audit, indent=2, allow_nan=False))
        finally:
            (output / 'range-receipt.json').write_text(json.dumps(reader.receipt(), indent=2))
    complete = {**record, 'complete': True, 'seconds': perf_counter() - started,
                'artifacts': {p.name: {'size': p.stat().st_size, 'sha256': sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output / 'completed.json').write_text(json.dumps(complete, indent=2, allow_nan=False))
    print(json.dumps({'complete': True, 'output': str(output), 'seconds': complete['seconds'], 'rows': len(metadata)}), flush=True)


if __name__ == '__main__':
    main()
