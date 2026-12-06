"""Slurm-only donor-heldout observed-pool screen of optional response constraints."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/deconvolution-program-screen-v1.json'))
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--input-manifest-sha256', required=True)
    parser.add_argument('--input-status', type=Path, required=True)
    parser.add_argument('--input-status-sha256', required=True)
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--expected-source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual deconvolution screen requires Slurm')
    if args.expected_source != os.environ['EMFM_JOB_SOURCE_COMMIT']:
        raise ValueError('Exact submitted source commit required')
    plan = json.loads(args.plan.read_text())
    if (('input_manifest_sha256' in plan and plan['input_manifest_sha256'] != args.input_manifest_sha256)
            or ('input_status_sha256' in plan and plan['input_status_sha256'] != args.input_status_sha256)):
        raise ValueError('Submitted input hashes must match the optional frozen view protocol')
    import pandas as pd
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output, validated_persistent_root
    from emfm.evaluation.program_screen import run_screen
    from emfm.evaluation.program_screen.inputs import validated_input
    root = validated_persistent_root(Path.cwd(), args.storage_root)
    if args.input.is_symlink() or not args.input.resolve().is_relative_to(root/'runs'/'deconvolution-program-inputs'):
        raise ValueError('Exact task-owned original input run required')
    source_plan = json.loads(Path('configs/deconvolution-program-source-v1.json').read_text())
    parent = validated_input(args.input, args.input_manifest_sha256, args.input_status, args.input_status_sha256, source_plan['asset']['sha256'])
    if parent['protocol_sha256'] != sha256_file(Path('configs/deconvolution-program-source-v1.json')):
        raise ValueError('Frozen original input protocol required')
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'deconvolution-program-screen', args.run_id,
                                           estimated_output_bytes=64*2**20, scratch_bytes=128*2**20)
    record = {'source_commit': args.expected_source, 'job_id': os.environ['SLURM_JOB_ID'], 'protocol': plan,
              'protocol_sha256': sha256_file(args.plan), 'input_manifest_sha256': args.input_manifest_sha256,
              'input_status_sha256': args.input_status_sha256,
              'input_job_id': parent['job_id'], 'input_source': parent['source_commit'], 'storage': storage}
    (output/'config.json').write_text(json.dumps(record, indent=2))
    metadata = pd.read_csv(args.input/'metadata.csv.gz')
    matrix = sparse.load_npz(args.input/'counts-cells-by-genes.npz')
    summary = run_screen(matrix, metadata, plan, output)
    complete = {**record, 'complete': True,
                'artifacts': {p.name: {'size': p.stat().st_size, 'sha256': sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(complete, indent=2, allow_nan=False))
    print(json.dumps({'complete': True, 'output': str(output), 'fit_calls': summary['fit_calls']}), flush=True)


if __name__ == '__main__':main()
