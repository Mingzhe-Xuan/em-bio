"""Slurm-only optional measurement-order known-anchor diagnostic."""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=Path('configs/deconvolution-measurement-order-v1.json'))
    p.add_argument('--storage-root', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--expected-source', required=True)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Actual data processing and fitting require Slurm')
    if os.environ['EMFM_JOB_SOURCE_COMMIT'] != args.expected_source:
        raise ValueError('Exact committed submitted source required')
    import gzip
    import subprocess
    from emfm.data.download import sha256_file
    from emfm.data.original_mixture_tasks import original_mixture_tasks
    from emfm.infrastructure.persistent_workspace import validated_persistent_root, persistent_task_output
    from emfm.evaluation.measurement_order.study import run
    plan = json.loads(args.plan.read_text())
    tasks, parent, parent_path, metadata = original_mixture_tasks('cellbench')
    original_blob = subprocess.check_output(['git', 'show', plan['original_protocol_commit'] + ':' + str(parent_path).replace('\\', '/')])
    if json.loads(original_blob) != parent:
        raise ValueError('Original native protocol roles, genes and calibration budget must remain unchanged')
    records = {}
    for platform in parent['platforms']:
        with gzip.open(Path(parent['cache_directory'])/platform/'metadata.jsonl.gz', 'rt') as f:
            records[platform] = [json.loads(line) for line in f]
        if [r['cell_id'] for r in records[platform]] != next(t for t in tasks if t['source'] == platform)['ids'].tolist():
            raise ValueError('Actual original metadata order required')
    validated_persistent_root(Path.cwd(), args.storage_root)
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'deconvolution-measurement-order', args.run_id,
                                             estimated_output_bytes=8*2**20, scratch_bytes=128*2**20)
    record = {'source_commit': args.expected_source, 'job_id': os.environ['SLURM_JOB_ID'], 'protocol': plan,
              'protocol_sha256': sha256_file(args.plan), 'parent_protocol_sha256': sha256_file(parent_path),
              'storage': storage, 'new_query_fits': 0}
    (output/'config.json').write_text(json.dumps(record, indent=2))
    summary = run(tasks, records, metadata['pseudocount'], plan['optimizer'], output)
    (output/'completed.json').write_text(json.dumps({**record, 'complete': True, 'artifacts': {
        q.name: {'size': q.stat().st_size, 'sha256': sha256_file(q)} for q in output.iterdir() if q.is_file()}}, indent=2))
    print(json.dumps({'complete': True, 'output': str(output), 'summary': summary}), flush=True)


if __name__ == '__main__':
    main()
