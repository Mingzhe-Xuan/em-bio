"""Slurm-only direct frozen-program shared-amplitude hypothesis check."""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=Path('configs/deconvolution-shared-amplitude-check-v1.json'))
    for key in ['program-parent', 'program-status', 'state-input', 'state-status', 'storage-root']:
        p.add_argument('--'+key, type=Path, required=True)
    for key in ['run-id', 'expected-source']:p.add_argument('--'+key, required=True)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT') != args.expected_source:
        p.error('Actual structure statistics, calibration and plots require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.infrastructure.persistent_workspace import validated_persistent_root, persistent_task_output
    from emfm.evaluation.shared_amplitude_check.study import run, write_json
    from emfm.evaluation.shared_amplitude_check.figures import plot
    code = Path(__file__).resolve().parents[2]
    plan_path = args.plan if args.plan.is_absolute() else code/args.plan
    settings = json.loads(plan_path.read_text())
    root = validated_persistent_root(Path.cwd(), args.storage_root)

    def validate(folder, status, spec):
        if (folder.is_symlink() or not folder.resolve().is_relative_to(root/'runs'/spec['category'])
                or status.is_symlink() or status.resolve() != Path.cwd()/'logs'/('job-'+spec['job_id']+'-status.json')
                or sha256_file(status) != spec['status_sha256']):
            raise ValueError('Exact owned successful immutable parent and terminal pin required')
        done = validated_method_run(folder, status, spec['source'], spec['manifest_sha256'])
        if done['job_id'] != spec['job_id'] or done['protocol_sha256'] != spec['protocol_sha256']:
            raise ValueError('Original parent job and protocol required')
        return done

    validate(args.program_parent, args.program_status, settings['program_parent'])
    validate(args.state_input, args.state_status, settings['state_input'])
    layout_path = args.state_input/'complete-eight-donor-layout.json'
    if sha256_file(layout_path) != settings['state_layout_sha256']:
        raise ValueError('Frozen full eight-donor independent-cell layout required')
    layout = json.loads(layout_path.read_text())
    if set(layout) != set(settings['donors']):raise ValueError('All eight original donors required')
    states = {}
    for donor, row in layout.items():
        folder, status = Path(row['directory']), Path(row['status'])
        spec = dict(row, job_id=status.name.removeprefix('job-').removesuffix('-status.json'),
                    category='deconvolution-state-mixture', protocol_sha256=settings['state_protocol_sha256'])
        done = validate(folder, status, spec)
        if done['donor'] != donor:raise ValueError('Original donor identity mismatch')
        states[donor] = folder
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'deconvolution-shared-amplitude-check',
                                           args.run_id, estimated_output_bytes=64*2**20, scratch_bytes=128*2**20)
    record = dict(source_commit=args.expected_source, job_id=os.environ['SLURM_JOB_ID'],
                  protocol_sha256=sha256_file(plan_path), storage=storage,
                  program_parent=settings['program_parent'], state_input=settings['state_input'],
                  state_layout_sha256=settings['state_layout_sha256'], all_parent_artifacts_verified=True,
                  no_program_or_deconvolution_refits=True)
    write_json(output/'config.json', record)
    summary = run(args.program_parent, states, settings, output)
    if not summary['complete']:
        raise RuntimeError('Full structural diagnostic incomplete; failures preserved, no subset adoption')
    plot(output, settings)
    write_json(output/'completed.json', dict(**record, complete=True, artifacts={
        q.name: dict(size=q.stat().st_size, sha256=sha256_file(q)) for q in output.iterdir() if q.is_file()}))
    print(json.dumps(dict(output=str(output), summary=summary)), flush=True)


if __name__ == '__main__':main()
