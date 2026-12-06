"""Slurm-only catalog semantic checks on a SHA-pinned adopted obs export."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/lineage-catalog-audit-v1.json'))
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--expected-source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual catalog audit requires Slurm')
    if args.expected_source != os.environ['EMFM_JOB_SOURCE_COMMIT']:
        raise ValueError('Exact submitted source required')
    import pandas as pd
    from emfm.data.download import sha256_file
    from emfm.data.lineage_catalog import audit_catalog
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started = perf_counter()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    source = json.loads(Path(plan['source_protocol']).read_text())['sources'][plan['source']]
    if args.inputs.is_symlink() or not args.inputs.resolve().is_relative_to(args.storage_root.resolve() / 'runs/lineage-remote-metadata'):
        raise ValueError('Owned adopted metadata run required')
    manifest = args.inputs / 'completed.json'
    if sha256_file(manifest) != plan['input_manifest_sha256']:
        raise ValueError('Exact adopted input manifest required')
    previous = json.loads(manifest.read_text())
    if previous['complete'] is not True or previous['source_commit'] != plan['expected_input_source']:
        raise ValueError('Exact adopted input source required')
    name = plan['input_metadata_name']
    if Path(name).name != name:
        raise ValueError('Literal metadata basename required')
    path = args.inputs / name
    expected = previous['artifacts'][name]
    if path.is_symlink() or path.stat().st_size != expected['size'] or sha256_file(path) != expected['sha256']:
        raise ValueError('Exact metadata size and complete SHA required')
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'lineage-catalog-audit', args.run_id,
                                           estimated_output_bytes=8 * 2**20, scratch_bytes=64 * 2**20)
    record = {'source_commit': args.expected_source, 'job_id': os.environ['SLURM_JOB_ID'], 'protocol': plan,
              'protocol_sha256': sha256_file(args.plan), 'storage': storage, 'input_manifest_sha256': plan['input_manifest_sha256'],
              'RNA_read': False, 'filters_applied': False, 'model_fitted': False}
    (output / 'config.json').write_text(json.dumps(record, indent=2))
    metadata = pd.read_csv(path)
    result = audit_catalog(metadata, source['columns'], source['missing_clone_labels'], plan['candidate_unassigned_patterns'],
                           max_examples=plan['max_examples'])
    (output / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    complete = {**record, 'complete': True, 'seconds': perf_counter() - started,
                'artifacts': {p.name: {'size': p.stat().st_size, 'sha256': sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output / 'completed.json').write_text(json.dumps(complete, indent=2, allow_nan=False))
    print(json.dumps({'complete': True, 'output': str(output), 'seconds': complete['seconds'], 'rows': result['rows']}), flush=True)


if __name__ == '__main__':
    main()
