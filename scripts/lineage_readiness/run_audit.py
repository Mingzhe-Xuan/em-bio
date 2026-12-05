"""Slurm-only LARRY eligibility audit; independent of the original audit."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/lineage-readiness-v1.json'))
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--expected-source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual lineage readiness requires Slurm')
    if args.expected_source != os.environ['EMFM_JOB_SOURCE_COMMIT']:
        raise ValueError('Exact submitted source required')
    from audit import audit_larry_readiness
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started = perf_counter(); plan = json.loads(args.plan.read_text())
    source_plan = json.loads(Path(plan['source_protocol']).read_text())['sources'][plan['source']]
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'lineage-readiness', args.run_id,
                         estimated_output_bytes=8*1024**2, scratch_bytes=128*1024**2)
    record = {'source_commit': args.expected_source, 'job_id': os.environ['SLURM_JOB_ID'],
              'protocol': plan, 'protocol_sha256': sha256_file(args.plan), 'storage': storage,
              'versions': {p: version(p) for p in ('numpy', 'scipy', 'pandas')}}
    (output/'config.json').write_text(json.dumps(record, indent=2))
    assets = {}
    for asset in source_plan['assets']:
        path = args.inputs/asset['name']
        if path.is_symlink() or not path.is_file() or path.stat().st_size != asset['size']:
            raise ValueError('Pinned source size/path required')
        sha = sha256_file(path)
        if sha != plan['input_sha256'][asset['name']]:
            raise ValueError('Previously adopted exact source SHA required')
        assets[asset['name']] = {'sha256': sha, 'size': path.stat().st_size, 'url': asset['url']}
    (output/'source-assets.json').write_text(json.dumps(assets, indent=2))
    result = audit_larry_readiness(args.inputs, plan)
    (output/'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    completed = {**record, 'complete': True, 'seconds': perf_counter()-started,
                 'artifacts': {p.name: {'size': p.stat().st_size, 'sha256': sha256_file(p)}
                               for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed, indent=2))
    print(json.dumps({'complete': True, 'output': str(output), 'rows': result['rows'],
                      'groups': len(result['groups']), 'seconds': completed['seconds']}), flush=True)


if __name__ == '__main__': main()
