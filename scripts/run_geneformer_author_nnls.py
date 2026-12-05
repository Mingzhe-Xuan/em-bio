"""Original full8/6 tasks with pinned author NNLS on fixed native features."""
import argparse
import json
import os
from pathlib import Path
import shutil
from time import perf_counter


def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist()))


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('cellbench', 'gse220605'), required=True)
    parser.add_argument('--representation-cache', type=Path, required=True)
    parser.add_argument('--asset-manifest', type=Path, required=True)
    parser.add_argument('--archive-directory', type=Path, default=Path('cache/foundation-source-archives'))
    parser.add_argument('--protocol', type=Path, default=Path('configs/geneformer-author-nnls-v1.json'))
    parser.add_argument('--durable-budget', type=Path, default=Path('configs/durable-output-phase-v1.json'))
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real native-feature inference requires Slurm')
    if Path(args.run_id).name != args.run_id or args.run_id in ('.', '..'):
        parser.error('Safe basename run ID required')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.pseudomixture_task import load_pseudomixture_task
    from emfm.data.geneformer_embeddings import load_embedding_cache, measured_views, verify_native_gate
    from emfm.data.geneformer_inputs import load_native_token_cache
    from emfm.data.resource_budget import bounded_output_reservation
    from emfm.data.independent_task import logratio_source_yields
    from emfm.models.author_nnls import load_author_nnls, author_nnls_fractions
    from emfm.models.deconvolution_baselines import source_yield_calibration, fraction_mse
    from emfm.models.count_mixture import rna_fractions_from_read_weights

    plan = json.loads(args.protocol.read_text())
    folds, source = load_pseudomixture_task(args.dataset)
    views, axes, encoding, encoded = load_embedding_cache(args.representation_cache)
    manifest = json.loads(args.asset_manifest.read_text())
    variant = manifest['variant']
    version = {'Geneformer-V1-10M': 'V1', 'Geneformer-V2-104M_CLcancer': 'V2'}.get(variant)
    if (plan['schema_version'] != 1 or args.dataset not in plan['datasets']
            or variant not in plan['publisher_variants'] or version is None
            or plan['reference_constructions'] != ['pooled-raw-counts-native', 'mean-pure-native']
            or plan['solver'] != 'nnls' or plan['normalize'] is not True
            or encoding['dataset'] != args.dataset or encoding['source'] != source
            or encoding['model_version'] != version or encoding['asset_manifest_sha256'] != sha256_file(args.asset_manifest)):
        raise ValueError('Exact frozen task/protocol/publisher/native representation required')
    _, token_axes, _, token_done = load_native_token_cache(encoding['input_directory'])
    _, gate = verify_native_gate(encoding['integration_directory'], token_done, args.asset_manifest, token_axes['sample_ids'])
    if gate['config_sha256'] != encoding['integration_config_sha256']:
        raise ValueError('Exact independent author-loader replay required')
    entry, provenance = load_author_nnls(args.archive_directory, plan['author_source'])
    task_path = Path('configs/cellbench-counts-pilot-v1.json' if args.dataset == 'cellbench' else 'configs/independent-cellmix-v1.json')
    components = json.loads(task_path.read_text())['component_order']
    ids = list(dict.fromkeys(str(s) for f in folds for s in f['sample_ids']))
    measured = measured_views(views, axes, ids)
    all_views = dict(views)
    all_views['concatenated-native-views'] = np.concatenate([views[k] for k in sorted(views)], axis=1)
    index = {s: i for i, s in enumerate(ids)}
    pool_index = {str(s): i for i, s in enumerate(axes['sample_ids']) if axes['kinds'][i] == 'reference-pooled'}
    bound = len(folds) * sum(v.shape[1] for v in measured.values()) * len(components) * 16 + 8 * 1024**2
    budget = bounded_output_reservation(json.loads(args.durable_budget.read_text()), 'native-reference-control', bound, shutil.disk_usage('.').free)
    output = Path('runs/native-reference-control') / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    config = {'commit': os.environ['EMFM_JOB_SOURCE_COMMIT'], 'job_id': os.environ['SLURM_JOB_ID'],
              'dataset': args.dataset, 'family': 'geneformer-author-nnls', 'publisher_variant': variant,
              'source': source, 'protocol': plan, 'protocol_sha256': sha256_file(args.protocol),
              'publisher_manifest_sha256': sha256_file(args.asset_manifest), 'author_source': provenance,
              'representation_cache': str(args.representation_cache), 'representation_config_sha256': encoded['config_sha256'],
              'measured_native_gate_config_sha256': gate['config_sha256'], 'feature_views': list(measured),
              'durable_output_budget': budget, 'durable_budget_sha256': sha256_file(args.durable_budget),
              'timing_scope': 'Main entry including imports/cache verification/readout/calibration/artifacts; excludes original encoding and pretraining',
              'scope': plan['scope']}
    write(output / 'config.json', config)
    metrics = []
    for fold in folds:
        folder = output / fold['name']
        folder.mkdir()
        sample_ids = fold['sample_ids']
        x = {k: v[[index[str(s)] for s in sample_ids]] for k, v in measured.items()}
        cal, query = fold['final_calibration'], fold['query']
        pools = [(fold['name'] + ':' if args.dataset == 'cellbench' else 'pure-pooled:') + c for c in components]
        if any(p not in pool_index for p in pools):
            raise ValueError('Every exact training-only original reference pool required')
        reference = fold['final_reference']
        signatures = {}
        for view in measured:
            signatures['pooled-raw-counts-native/' + view] = all_views[view][[pool_index[p] for p in pools]].T
            rows = [reference[fold['pure_components'][reference] == k] for k in range(len(components))]
            if any(len(r) == 0 for r in rows):
                raise ValueError('Every component needs permitted final pure reference libraries')
            signatures['mean-pure-native/' + view] = np.column_stack([x[view][r].mean(axis=0) for r in rows])
        predictions, calibrations = {}, {}
        for key, signature in signatures.items():
            _, view = key.split('/', 1)
            raw = author_nnls_fractions(entry, signature, x[view][np.r_[cal, query]], components, sample_ids[np.r_[cal, query]].tolist())
            replay = author_nnls_fractions(entry, signature, x[view][np.r_[cal, query]], components, sample_ids[np.r_[cal, query]].tolist())
            np.testing.assert_allclose(raw, replay, atol=1e-10, rtol=1e-10)
            labels, groups = fold['labels'], fold['groups']
            gain = (source_yield_calibration(raw[:len(cal)], labels[cal], 1e-8) if args.dataset == 'cellbench'
                    else logratio_source_yields(raw[:len(cal)], labels[cal], groups[cal], 1e-8))
            calibrated = rna_fractions_from_read_weights(raw[len(cal):], gain['relative_source_yields'])
            calibrations[key] = gain
            for kind, values in (('author-raw', raw[len(cal):]), ('empirically-calibrated', calibrated)):
                predictions[key + '/' + kind] = values
                mse = fraction_mse(values, labels[query], groups[query])
                metrics.append({'fold': fold['name'], 'model': key + '/' + kind,
                                'nominal_fraction_macro_mse': mse, 'nominal_fraction_macro_rmse': float(np.sqrt(mse)),
                                'author_replay_verified': True})
        np.savez_compressed(folder / 'signatures.npz', **signatures)
        np.savez_compressed(folder / 'predictions.npz', sample_ids=sample_ids[query], nominal_fractions=fold['labels'][query],
                            composition_groups=fold['groups'][query], **predictions)
        write(folder / 'calibrations.json', calibrations)
        write(folder / 'split.json', {**{k: sample_ids[fold[k]] for k in ('final_reference', 'final_calibration', 'query')}, 'pool_ids': pools})
        print('completed_author_nnls_fold=' + fold['name'], flush=True)
    write(output / 'metrics.json', metrics)
    done = {**config, 'config_sha256': sha256_file(output / 'config.json'), 'eligible_folds': len(folds),
            'seconds': perf_counter() - started, 'all_author_replays_verified': True,
            'artifacts': {p.relative_to(output).as_posix(): {'size': p.stat().st_size, 'sha256': sha256_file(p)}
                          for p in output.rglob('*') if p.is_file() and p.name != 'config.json'}}
    write(output / 'completed.json', done)
    print(json.dumps({'completed': str(output), 'eligible_folds': len(folds)}), flush=True)


if __name__ == '__main__':
    main()
