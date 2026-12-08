"""Analyze both predeclared later-ready baselines after their full original runs."""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('request', 'storage-root'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('request-sha256', 'expected-source', 'run-id'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--plots', action='store_true')
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT') != a.expected_source:
        p.error('Actual paired statistics require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_bundle, validated_method_run
    from emfm.evaluation.paired_analysis.deferred import BASE_PARENTS, settings_for_completed
    from emfm.evaluation.paired_analysis.study import run, plot_effects
    from emfm.infrastructure.persistent_workspace import validated_persistent_root, persistent_task_output
    repo, code = Path.cwd(), Path(__file__).resolve().parents[2]
    root = validated_persistent_root(repo, a.storage_root)
    plan_path = code / 'configs/deconvolution-paired-deferred-strong-v1.json'
    plan = json.loads(plan_path.read_text())
    base_path = code / plan['base_plan']
    if sha256_file(base_path) != plan['base_plan_sha256']:
        raise ValueError('Unchanged original paired protocol required')
    base = json.loads(base_path.read_text())
    if (a.request.is_symlink() or not a.request.resolve().is_relative_to(root / 'cache/paired-analysis-v1')
            or sha256_file(a.request) != a.request_sha256):
        raise ValueError('Owned immutable explicit original-producer request required')
    request = json.loads(a.request.read_text())
    if set(request) != set(BASE_PARENTS) | set(plan['baselines']):
        raise ValueError('All original main/input and both declared comparator paths required')
    parents, frozen = {}, {}
    index = None
    for name in (*BASE_PARENTS, *plan['baselines']):
        folder, status = Path(request[name]['directory']), Path(request[name]['status'])
        category = base['parents'][name]['category'] if name in BASE_PARENTS else 'external-baseline-runs'
        if (folder.is_symlink() or not folder.resolve().is_relative_to(root / 'runs' / category)
                or status.is_symlink() or not status.resolve().is_relative_to(repo / 'logs')):
            raise ValueError('Exact owned original producer paths required')
        if name in BASE_PARENTS:
            spec = base['parents'][name]
        else:
            declared = plan['baselines'][name]
            if folder.name != declared['run_id'] or status.name != 'job-' + declared['job_id'] + '-status.json':
                raise ValueError('Exactly the previously declared original run and job required')
            spec = {**declared, 'manifest_sha256': sha256_file(folder / 'completed.json'),
                    'status_sha256': sha256_file(status)}
        if sha256_file(status) != spec['status_sha256']:
            raise ValueError('Exact original terminal status required')
        if name == 'input-bundle':
            index, done = validated_bundle(folder, status, spec['source'], spec['manifest_sha256'])
        else:
            done = validated_method_run(folder, status, spec['source'], spec['manifest_sha256'])
        if done['job_id'] != spec['job_id']:
            raise ValueError('Exact original job identity required')
        if name in BASE_PARENTS:
            if done['protocol_sha256'] != spec['protocol_sha256']:
                raise ValueError('Exact original main/input protocol required')
        else:
            frozen[name] = {'spec': spec, 'done': done,
                            'folds': json.loads((folder / 'folds.json').read_text()),
                            'summary': json.loads((folder / 'summary.json').read_text())}
        parents[name] = folder
    settings, audit = settings_for_completed(base, plan, frozen, index)
    output, storage = persistent_task_output(repo, a.storage_root, 'deconvolution-paired-analysis', a.run_id,
                                             estimated_output_bytes=64 * 2**20, scratch_bytes=128 * 2**20)
    (output / 'settings.json').write_text(json.dumps(settings, indent=2, allow_nan=False))
    record = {'source_commit': a.expected_source, 'job_id': os.environ['SLURM_JOB_ID'],
              'protocol_sha256': sha256_file(plan_path), 'base_protocol_sha256': sha256_file(base_path),
              'request_sha256': a.request_sha256, 'storage': storage,
              'validated_complete_original_baselines': audit, 'original_paired_statistics_unchanged': True,
              'full_refits': False, 'population_CI': False}
    (output / 'config.json').write_text(json.dumps(record, indent=2))
    summary = run(parents['input-bundle'], index, parents, settings, output)
    if a.plots:
        plot_effects(output)
    (output / 'completed.json').write_text(json.dumps({**record, 'complete': True, 'artifacts': {
        q.name: {'size': q.stat().st_size, 'sha256': sha256_file(q)}
        for q in output.iterdir() if q.is_file()}}, indent=2))
    print(json.dumps({'output': str(output), 'summary': summary}), flush=True)


if __name__ == '__main__':
    main()
