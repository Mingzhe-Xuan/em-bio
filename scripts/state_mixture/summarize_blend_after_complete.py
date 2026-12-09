"""Slurm-only continuation of all eight queued strong-control producers."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['roster', 'original-layout', 'storage-root']:
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ['roster-sha256', 'original-layout-sha256', 'expected-source', 'run-id']:
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--plots', action='store_true')
    args = parser.parse_args()
    if (not os.environ.get('SLURM_JOB_ID')
            or os.environ.get('EMFM_JOB_SOURCE_COMMIT') != args.expected_source):
        parser.error('Complete donor adoption and mechanism aggregation require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.state_mixture.completion import completed_donor_layout
    from emfm.infrastructure.persistent_workspace import validated_persistent_root, persistent_task_output
    code = Path(__file__).resolve().parents[2]
    plan = code / 'configs/deconvolution-state-mixture-strong-blend-v1.json'
    protocol = sha256_file(plan)
    if args.roster.is_symlink() or sha256_file(args.roster) != args.roster_sha256:
        raise ValueError('Exact immutable queued producer roster required')
    roster = json.loads(args.roster.read_text())
    settings = json.loads(plan.read_text())
    root = validated_persistent_root(Path.cwd(), args.storage_root)
    layout = completed_donor_layout(roster, settings['donors'], storage_root=root,
                                    repository=Path.cwd(), protocol=protocol)
    if sha256_file(args.roster) != args.roster_sha256:
        raise ValueError('The queued producer roster changed during adoption')
    output, storage = persistent_task_output(Path.cwd(), root,
        'deconvolution-state-mixture-summary-inputs', args.run_id,
        estimated_output_bytes=2**20)
    layout_path = output / 'complete-eight-donor-layout.json'
    layout_path.write_text(json.dumps(layout, indent=2))
    digest = sha256_file(layout_path)
    command = [sys.executable, str(Path(__file__).with_name('summarize_blend.py')),
        '--layout', str(layout_path), '--layout-sha256', digest,
        '--original-layout', str(args.original_layout),
        '--original-layout-sha256', args.original_layout_sha256,
        '--storage-root', str(root), '--expected-source', args.expected_source,
        '--run-id', args.run_id]
    if args.plots:
        command.append('--plots')
    config = dict(source_commit=args.expected_source, job_id=os.environ['SLURM_JOB_ID'],
        roster_sha256=args.roster_sha256, protocol_sha256=protocol,
        original_layout_sha256=args.original_layout_sha256, layout_sha256=digest,
        original_donors=settings['donors'], all_producer_artifacts_audited=True,
        no_refits=True, storage=storage, command=command)
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    subprocess.run(command, check=True)
    (output / 'completed.json').write_text(json.dumps({**config, 'complete': True,
        'artifacts': {p.name: dict(size=p.stat().st_size, sha256=sha256_file(p))
                      for p in output.iterdir() if p.is_file()}}, indent=2))
    print('COMPLETE_STRONG_CONTROL_MECHANISM_CONTINUATION', str(output), flush=True)


if __name__ == '__main__':
    main()
