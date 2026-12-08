"""Slurm-only capacity point delegated to the original verified count runners."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=Path('configs/deconvolution-program-capacity-v1.json'))
    p.add_argument('--dataset', choices=['kang-baron', 'cellbench', 'gse220605'], required=True)
    p.add_argument('--program-count', type=int, required=True)
    p.add_argument('--storage-root', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--expected-source', required=True)
    prefixes = ['raw', 'baseline', 'kang', 'baron', 'pancreas', 'profile', 'coherent', 'program']
    for name in prefixes:
        p.add_argument('--' + name + '-input', type=Path)
        p.add_argument('--' + name + '-status', type=Path)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT') != a.expected_source:
        p.error('Real program capacity analysis requires Slurm and the exact submitted source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.program_capacity import capacity_plan, validate_metrics
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    code = Path(__file__).resolve().parents[2]
    settings_path = a.plan if a.plan.is_absolute() else code / a.plan
    settings = json.loads(settings_path.read_text())
    base_path = code / settings['base_protocol']
    derived = capacity_plan(json.loads(base_path.read_text()), settings, a.program_count)
    if a.dataset == 'kang-baron' and any(
            getattr(a, name + suffix) is None for name in prefixes for suffix in ('_input', '_status')):
        p.error('All original biological parent inputs and statuses are required')
    output, storage = persistent_task_output(
        Path.cwd(), a.storage_root, 'deconvolution-program-capacity-controller', a.run_id,
        estimated_output_bytes=8 * 2**20, scratch_bytes=128 * 2**20)
    record = {'source_commit': a.expected_source, 'job_id': os.environ['SLURM_JOB_ID'],
              'dataset': a.dataset, 'program_count': a.program_count, 'storage': storage,
              'protocol_sha256': sha256_file(settings_path),
              'base_protocol_sha256': sha256_file(base_path)}
    (output / 'config.json').write_text(json.dumps(record, indent=2))
    plan_path = output / 'derived-count-plan.json'
    plan_path.write_text(json.dumps(derived, indent=2))
    biological = a.dataset == 'kang-baron'
    script = 'run.py' if biological else 'run_native.py'
    command = [sys.executable, str(code / 'scripts/count_supported_programs' / script),
               '--plan', str(plan_path), '--storage-root', str(a.storage_root),
               '--run-id', a.run_id, '--expected-source', a.expected_source]
    if biological:
        for name in prefixes:
            command += ['--' + name + '-input', str(getattr(a, name + '_input')),
                        '--' + name + '-status', str(getattr(a, name + '_status'))]
    else:
        command += ['--dataset', a.dataset]
    with (output / 'delegated.stdout').open('x') as out, (output / 'delegated.stderr').open('x') as err:
        result = subprocess.run(command, stdout=out, stderr=err)
    (output / 'delegation.json').write_text(json.dumps({'command': command, 'returncode': result.returncode}, indent=2))
    if result.returncode:
        raise RuntimeError('Original count runner failed; original and delegated outputs retained')
    category = 'deconvolution-program-capacity' + ('' if biological else '-native')
    child = a.storage_root / 'runs' / category / a.run_id
    completed = json.loads((child / 'completed.json').read_text())
    if (not completed['complete'] or completed['source_commit'] != a.expected_source
            or completed['job_id'] != os.environ['SLURM_JOB_ID']
            or completed['protocol_sha256'] != sha256_file(plan_path)):
        raise ValueError('Successful same-job/same-source delegated count producer required')
    for name, info in completed['artifacts'].items():
        path = child / name
        if (Path(name).name != name or path.is_symlink() or path.stat().st_size != info['size']
                or sha256_file(path) != info['sha256']):
            raise ValueError('All delegated count artifacts must match their complete manifest')
    summary = json.loads((child / 'summary.json').read_text())
    metrics = validate_metrics(summary, a.dataset, a.program_count, settings)
    (output / 'summary.json').write_text(json.dumps({'metrics': metrics, 'child_directory': str(child),
        'child_manifest_sha256': sha256_file(child / 'completed.json'),
        'main_method_reselected': False, 'all_failed_points_retained': True}, indent=2))
    record.update(complete=True, artifacts={
        path.name: {'size': path.stat().st_size, 'sha256': sha256_file(path)}
        for path in output.iterdir() if path.is_file()})
    (output / 'completed.json').write_text(json.dumps(record, indent=2))
    print(json.dumps({'complete': True, 'output': str(output), 'metrics': metrics}), flush=True)


if __name__ == '__main__':
    main()
