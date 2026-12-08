"""Slurm-only paired error analysis on frozen original successful producers."""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=Path('configs/deconvolution-paired-analysis-v1.json'))
    p.add_argument('--layout', type=Path, required=True)
    p.add_argument('--layout-sha256', required=True)
    p.add_argument('--storage-root', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--expected-source', required=True)
    p.add_argument('--plots', action='store_true')
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT') != a.expected_source:
        p.error('Real paired-error statistics and figures require Slurm and exact submitted source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_bundle, validated_method_run
    from emfm.evaluation.paired_analysis.study import run, plot_effects
    from emfm.infrastructure.persistent_workspace import validated_persistent_root, persistent_task_output
    code = Path(__file__).resolve().parents[2]
    plan_path = a.plan if a.plan.is_absolute() else code / a.plan
    settings = json.loads(plan_path.read_text())
    if sha256_file(a.layout) != a.layout_sha256:
        raise ValueError('Exact explicit producer layout required')
    layout = json.loads(a.layout.read_text())
    root = validated_persistent_root(Path.cwd(), a.storage_root)
    parents = {}
    for name, spec in settings['parents'].items():
        entry = layout[name]
        directory, status = Path(entry['directory']), Path(entry['status'])
        if (directory.is_symlink() or not directory.resolve().is_relative_to(root / 'runs' / spec['category'])
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd() / 'logs')):
            raise ValueError('Owned original parent and durable status paths required')
        if spec.get('status_sha256') and sha256_file(status) != spec['status_sha256']:
            raise ValueError('Frozen successful parent status SHA required')
        if name == 'input-bundle':
            index, record = validated_bundle(directory, status, spec['source'], spec['manifest_sha256'])
        else:
            record = validated_method_run(directory, status, spec['source'], spec['manifest_sha256'])
        if record['job_id'] != spec['job_id'] or record['protocol_sha256'] != spec['protocol_sha256']:
            raise ValueError('Frozen original job and protocol required for parent: ' + name)
        if 'method' in spec and record.get('method') != spec['method']:
            raise ValueError('Exact comparator method identity required')
        if name in settings['comparators'] and (
                record['input_manifest_sha256'] != settings['parents']['input-bundle']['manifest_sha256']
                or record['input_source'] != settings['parents']['input-bundle']['source']):
            raise ValueError('Same original complete input bundle required for every comparator')
        parents[name] = directory
    output, storage = persistent_task_output(Path.cwd(), a.storage_root, 'deconvolution-paired-analysis', a.run_id,
        estimated_output_bytes=64 * 2**20, scratch_bytes=128 * 2**20)
    record = {'source_commit': a.expected_source, 'job_id': os.environ['SLURM_JOB_ID'],
              'protocol_sha256': sha256_file(plan_path), 'layout_sha256': a.layout_sha256,
              'storage': storage, 'plots_requested': a.plots}
    (output / 'config.json').write_text(json.dumps(record, indent=2))
    summary = run(parents['input-bundle'], index, parents, settings, output)
    if a.plots:
        plot_effects(output)
    (output / 'completed.json').write_text(json.dumps({**record, 'complete': True, 'artifacts': {
        path.name: {'size': path.stat().st_size, 'sha256': sha256_file(path)}
        for path in output.iterdir() if path.is_file()}}, indent=2))
    print(json.dumps({'complete': True, 'output': str(output), 'summary': summary}), flush=True)


if __name__ == '__main__':
    main()
