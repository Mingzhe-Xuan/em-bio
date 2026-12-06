"""Slurm-only external human inputs for the unchanged observed-count study."""
import argparse
import gzip
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/lineage-human-count-inputs-v1.json'))
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--expected-source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual human count input preparation requires Slurm')
    if args.expected_source != os.environ['EMFM_JOB_SOURCE_COMMIT']:
        raise ValueError('Exact submitted source required')
    import numpy as np
    import pandas as pd
    from emfm.data.download import sha256_file
    from emfm.data.lineage_human_counts import prepare_tasks
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started = perf_counter()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    source = json.loads(Path(plan['source_protocol']).read_text())['sources'][plan['source']]
    if args.inputs.is_symlink() or not args.inputs.resolve().is_relative_to(args.storage_root.resolve() / 'runs/lineage-remote-metadata'):
        raise ValueError('Owned exact raw-assignment audit required')
    manifest = args.inputs / 'completed.json'
    if sha256_file(manifest) != plan['input_manifest_sha256']:
        raise ValueError('Pinned raw-assignment manifest required')
    previous = json.loads(manifest.read_text())
    if previous['complete'] is not True or previous['source_commit'] != plan['expected_input_source']:
        raise ValueError('Pinned raw-assignment source required')
    for name in ('metadata.csv.gz', 'raw-assignment.json'):
        path = args.inputs / name
        expected = previous['artifacts'][name]
        if path.is_symlink() or path.stat().st_size != expected['size'] or sha256_file(path) != expected['sha256']:
            raise ValueError('Exact adopted raw metadata artifact required')
    raw = json.loads((args.inputs / 'raw-assignment.json').read_text())
    if raw['prefix_exactly_matches_raw_absence'] is not True:
        raise ValueError('Unresolved raw/composite identity conflict')
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'lineage-predictive-audit', args.run_id,
                                           estimated_output_bytes=32 * 2**20, scratch_bytes=64 * 2**20)
    record = {'source_commit': args.expected_source, 'job_id': os.environ['SLURM_JOB_ID'], 'protocol': plan,
              'protocol_sha256': sha256_file(args.plan), 'storage': storage, 'input_manifest_sha256': plan['input_manifest_sha256'],
              'RNA_read': False, 'physical_capture_identified': False, 'foundation_model_comparison': False}
    (output / 'config.json').write_text(json.dumps(record, indent=2))
    metadata = pd.read_csv(args.inputs / 'metadata.csv.gz')
    tasks, inventory, catalog = prepare_tasks(metadata, plan, source['columns'])
    (output / 'inventory.json').write_text(json.dumps(inventory, indent=2, allow_nan=False))
    if list(tasks) != plan['expected_task_ids']:
        raise ValueError('Predeclared early-only domains differ; inventory retained for review')
    for name, arrays in tasks.items():
        np.savez_compressed(output / (name + '.npz'), **arrays)
    with gzip.open(output / 'global-label-catalog.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump(catalog, stream, allow_nan=False)
    complete = {**record, 'complete': True, 'all_ready_for_study': inventory['all_ready_for_study'], 'seconds': perf_counter() - started,
                'artifacts': {p.name: {'size': p.stat().st_size, 'sha256': sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output / 'completed.json').write_text(json.dumps(complete, indent=2, allow_nan=False))
    print(json.dumps({'complete': True, 'output': str(output), 'seconds': complete['seconds'],
                      'tasks': len(tasks), 'all_ready_for_study': inventory['all_ready_for_study']}), flush=True)


if __name__ == '__main__':
    main()
