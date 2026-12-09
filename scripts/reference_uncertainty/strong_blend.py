"""Slurm-only strong-neighbor fits on the unchanged original reference deletions."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['kang', 'baron'], required=True)
    for name in ['layout', 'source-cache', 'archive-cache', 'rscript', 'storage-root']:
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ['layout-sha256', 'expected-source', 'run-id']:
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    if (not os.environ.get('SLURM_JOB_ID')
            or os.environ.get('EMFM_JOB_SOURCE_COMMIT') != args.expected_source):
        parser.error('Actual strong-reference refits require Slurm and exact submitted source')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run, validated_bundle
    from emfm.evaluation.external_baselines.providers import Provider
    from emfm.evaluation.donor_bootstrap.inputs import load_cases
    from emfm.evaluation.reference_uncertainty.strong_blend import primary_traces, run, COMPARATORS
    from emfm.infrastructure.persistent_workspace import validated_persistent_root, persistent_task_output
    code = Path(__file__).resolve().parents[2]
    plan = code / 'configs/deconvolution-reference-uncertainty-strong-blend-v1.json'
    settings = json.loads(plan.read_text())
    base_path = code / settings['base_plan']
    author = code / settings['author_manifest']
    if (sha256_file(base_path) != settings['base_plan_sha256']
            or sha256_file(author) != settings['author_manifest_sha256']):
        raise ValueError('Exact unchanged original protocol and author catalogue required')
    base = json.loads(base_path.read_text())
    model_path = code / base['model_plan']
    if (sha256_file(model_path) != base['model_plan_sha256']
            or settings['primary_method'] != base['primary_method']
            or settings['primary_method'] != 'shared_count4'):
        raise ValueError('Original M4 model and budgets required')
    model = json.loads(model_path.read_text())
    root = validated_persistent_root(Path.cwd(), args.storage_root)
    if args.layout.is_symlink() or sha256_file(args.layout) != args.layout_sha256:
        raise ValueError('Exact frozen original and strong-neighbor parent layout required')
    layout = json.loads(args.layout.read_text())
    if set(layout) != set(settings['parents']):
        raise ValueError('Every declared original and strong-neighbor parent required')
    parents = {}
    records = {}
    for name, spec in settings['parents'].items():
        folder, status = Path(layout[name]['directory']), Path(layout[name]['status'])
        if (folder.is_symlink() or not folder.resolve().is_relative_to(root / 'runs' / spec['category'])
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd() / 'logs')
                or sha256_file(status) != spec['status_sha256']):
            raise ValueError('Exact owned original producer paths and successful status SHA required')
        if name == 'input-bundle':
            index, record = validated_bundle(folder, status, spec['source'], spec['manifest_sha256'])
        else:
            record = validated_method_run(folder, status, spec['source'], spec['manifest_sha256'])
        if record['job_id'] != spec['job_id'] or record['protocol_sha256'] != spec['protocol_sha256']:
            raise ValueError('Every exact original job and protocol required')
        parents[name], records[name] = folder, record
    cases = load_cases(parents['main-biology'], parents['input-bundle'], index,
                       parents['emixed-rna'], base, model, args.dataset)
    original = parents['reference-' + args.dataset]
    if records['reference-' + args.dataset]['dataset'] != args.dataset:
        raise ValueError('Matching original completed reference-deletion cohort required')
    cache = primary_traces(original, cases, base['datasets'][args.dataset]['donors'])
    anchors = {}
    all_keys = {(r['dataset'], r['fold']) for r in index}
    for method in COMPARATORS:
        rows = json.loads((parents[method] / 'folds.json').read_text())
        if (len(rows) != 34 or {(r['dataset'], r['fold']) for r in rows} != all_keys
                or any(r['method'] != method or not r['qualified'] for r in rows)):
            raise ValueError('Complete original34 native BLEND producer required')
        anchors[method] = {}
        for case in cases:
            context = case['inference']
            items = [r for r in index if (r['dataset'], r['fold']) == (args.dataset, context.case_id)]
            if len(items) != 1:
                raise ValueError('One exact original biological query input required')
            item = items[0]
            with np.load(parents[method] / (item['directory'] + '-predictions.npz'), allow_pickle=False) as z:
                if (z['prediction'].shape != (1, len(context.types))
                        or list(z['ids'].astype(str)) != item['query_ids']
                        or not np.array_equal(z['truth'], np.asarray(case['truth'])[None, :])):
                    raise ValueError('Exact original BLEND query, type and scoring axes required')
                anchors[method][context.case_id] = z['prediction'][0].copy()
    providers = {m: Provider(m, args.source_cache, args.archive_cache, args.rscript,
                            seed=settings['provider_seed']) for m in COMPARATORS}
    output, storage = persistent_task_output(Path.cwd(), root,
        'deconvolution-reference-uncertainty-strong-blend', args.run_id,
        estimated_output_bytes=128*2**20, scratch_bytes=128*2**20)
    config = dict(source_commit=args.expected_source, job_id=os.environ['SLURM_JOB_ID'],
        protocol_sha256=sha256_file(plan), base_protocol_sha256=sha256_file(base_path),
        model_plan_sha256=sha256_file(model_path), layout_sha256=args.layout_sha256,
        author_manifest_sha256=sha256_file(author), dataset=args.dataset, storage=storage,
        original_primary_producer=settings['parents']['reference-' + args.dataset],
        original_native_producers={m: settings['parents'][m] for m in COMPARATORS},
        both_fixed_query_and_whole_cohort_estimands=True, original_main_replaced=False)
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    summary = run(cases, base, settings, args.dataset, output, cache, providers, anchors)
    (output / 'completed.json').write_text(json.dumps({**config, 'complete': True,
        'artifacts': {p.name: dict(size=p.stat().st_size, sha256=sha256_file(p))
                      for p in output.iterdir() if p.is_file()}}, indent=2))
    print(json.dumps(dict(output=str(output), summary=summary)), flush=True)


if __name__ == '__main__':
    main()
