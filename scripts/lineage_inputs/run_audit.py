"""Slurm-only audit of public lineage inputs and conditional observation checks."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from inspect_inputs import audit_larry, audit_chspc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/lineage-inputs-v1.json'))
    parser.add_argument('--source', choices=['larry_invitro', 'chspctrack'], required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--expected-source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual lineage data processing requires Slurm')
    if os.environ['EMFM_JOB_SOURCE_COMMIT'] != args.expected_source:
        raise ValueError('Exact submitted source commit required')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from importlib.metadata import version
    started = perf_counter()
    full_plan = json.loads(args.plan.read_text()); plan = full_plan['sources'][args.source]
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'lineage-input-audit', args.run_id,
                            estimated_output_bytes=8*1024**2, scratch_bytes=256*1024**2)
    record = {'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT'], 'job_id': os.environ['SLURM_JOB_ID'],
              'input_source': args.source, 'protocol': plan, 'protocol_sha256': sha256_file(args.plan), 'storage': storage,
              'versions': {name: version(name) for name in ('numpy', 'scipy', 'pandas', 'h5py')}}
    (output/'config.json').write_text(json.dumps(record, indent=2))
    assets = {}
    for asset in plan['assets']:
        path = args.inputs/asset['name']
        if path.is_symlink() or not path.is_file() or path.stat().st_size != asset['size']:
            raise ValueError('Exact pinned input size and unlinked file required: '+asset['name'])
        assets[asset['name']] = {'size': path.stat().st_size, 'sha256': sha256_file(path), 'url': asset['url'], 'etag': asset['etag']}
    (output/'source-assets.json').write_text(json.dumps(assets, indent=2))
    result = (audit_larry if args.source == 'larry_invitro' else audit_chspc)(args.inputs, output, plan)
    completed = {**record, 'seconds': perf_counter()-started, 'complete': True,
                 'RNA_matrix_read': False, 'true_mechanism_accuracy_established': False,
                 'artifacts': {p.name: {'size': p.stat().st_size, 'sha256': sha256_file(p)}
                               for p in output.iterdir() if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed, indent=2))
    print(json.dumps({'output': str(output), 'groups': len(result['groups']), 'complete': True,
                      'seconds': completed['seconds']}), flush=True)


if __name__ == '__main__':
    main()
