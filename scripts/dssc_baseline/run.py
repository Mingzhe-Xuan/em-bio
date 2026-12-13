"""Slurm-only DSSC fits/scoring against the immutable original input bundle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['input', 'input-status', 'source-cache', 'rscript', 'output']:
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--protocol', type=Path, default=Path('configs/dssc-comparison-v1.json'))
    parser.add_argument('--dataset', choices=['all', 'kang', 'baron', 'cellbench', 'gse220605'], default='all')
    parser.add_argument('--fold', help='Exact original fold directory, for independent per-fold jobs')
    parser.add_argument('--diagnose-only', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual data processing requires the immutable Slurm snapshot launcher')
    from scipy import sparse
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.external_baselines.study import calibrated_prediction, summarize
    from emfm.models.deconvolution_baselines import fraction_mse
    from emfm.evaluation.dssc_baseline.adapter import fit, preprocess, verified_author
    from emfm.evaluation.dssc_baseline.anchors import inference_batch

    protocol = json.loads(args.protocol.read_text(encoding='utf-8'))
    method = protocol.get('method_name', 'dssc-quickcv-source-markers-full-rna')
    spec = protocol['input']
    if sha256_file(args.input_status) != spec['status_sha256']:
        raise ValueError('Exact original input job receipt required')
    index, parent = validated_bundle(args.input, args.input_status, spec['source'], spec['manifest_sha256'])
    manifest = json.loads(Path(protocol['author_manifest']).read_text(encoding='utf-8'))
    author = verified_author(args.source_cache, manifest)
    if manifest['methods']['dssc']['revision'] != protocol['author_revision']:
        raise ValueError('Protocol and source revision differ')
    args.output.mkdir(parents=True, exist_ok=False)
    config = {'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT'], 'job_id': os.environ['SLURM_JOB_ID'],
              'protocol_sha256': sha256_file(args.protocol), 'protocol': protocol,
              'input_manifest_sha256': spec['manifest_sha256'], 'input_job': parent['job_id'],
              'author_revision': protocol['author_revision'], 'diagnose_only': args.diagnose_only}
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    selected = [r for r in index if r['dataset'] in protocol['datasets'] and
                (args.dataset == 'all' or r['dataset'] == args.dataset) and
                (args.fold is None or r['directory'] == args.fold)]
    if not selected:
        raise ValueError('Requested original folds must exist')
    rows = []
    for item in selected:
        folder = args.input / item['directory']
        row = {'dataset': item['dataset'], 'fold': item['fold'], 'directory': item['directory'],
               'method': method, 'qualified': False, 'MSE': None}
        try:
            with np.load(folder / 'input.npz', allow_pickle=False) as z:
                x, types, labels = z['queries'], z['source_types'], z['calibration_labels']
                source_groups = z['source_groups']
            source = sparse.load_npz(folder / 'source-counts.npz')
            k = len(item['components'])
            seed = int.from_bytes(hashlib.sha256((str(protocol['seed']) + '|' + item['dataset'] + '|' + item['fold']).encode()).digest()[:4], 'big')
            batch, batch_detail = inference_batch(item['dataset'], x, source, types, source_groups, k,
                seed, protocol, item.get('original_case_audit'))
            row['input_adaptation'] = batch_detail
            if args.diagnose_only:
                _, _, genes, _, detail = preprocess(batch, source, types, k, protocol['preprocessing'])
                row.update(diagnostic=detail, diagnostic_ok=True)
            else:
                predictions, qualified, detail = fit(batch, source, types, k, protocol, author,
                                                     args.rscript, args.output / item['directory'], seed)
                if batch_detail['enabled']:
                    np.savez_compressed(args.output / (item['directory'] + '-derived-anchor-predictions.npz'),
                                        **{name: values[len(x):] for name, values in predictions.items()})
                    predictions = {name: values[:len(x)] for name, values in predictions.items()}
                # Native fit, CV and reference-only alignment have finished.
                # Only now apply the existing permitted training calibration.
                cal_groups = [json.dumps(a.tolist(), separators=(',', ':')) for a in labels]
                calibrated = {}
                gains = {}
                for name, raw in predictions.items():
                    calibrated[name], gains[name] = calibrated_prediction(item['dataset'], raw, labels, cal_groups)
                # Evaluation fractions are first loaded after all fitting and calibration.
                with np.load(folder / 'evaluation.npz', allow_pickle=False) as z:
                    truth, groups = z['truth'], z['groups']
                nc = len(labels)
                errors = {name: {'calibrated_MSE': fraction_mse(calibrated[name], truth, groups),
                                  'uncalibrated_MSE': fraction_mse(predictions[name][nc:], truth, groups)}
                          for name in predictions}
                row.update(qualified=qualified, MSE=errors['full-rna']['calibrated_MSE'] if qualified else None,
                           retained_MSE_if_capped=errors['full-rna']['calibrated_MSE'], readouts=errors,
                           native=detail['native'], fit_seconds=detail['total_fit_seconds'],
                           target=item['target'], source_unit=item['source_unit'])
                np.savez_compressed(args.output / (item['directory'] + '-predictions.npz'),
                                    truth=truth, groups=groups, **{'raw_' + n: a for n, a in predictions.items()},
                                    **{'calibrated_' + n: a for n, a in calibrated.items()})
                (args.output / (item['directory'] + '-calibration.json')).write_text(json.dumps(gains, indent=2,
                    default=lambda a: a.tolist() if hasattr(a, 'tolist') else a), encoding='utf-8')
        except (ValueError, RuntimeError, OSError, FloatingPointError, subprocess.TimeoutExpired) as exc:
            row.update(error=type(exc).__name__ + ': ' + str(exc))
            (args.output / (item['directory'] + '-error.txt')).write_text(traceback.format_exc(), encoding='utf-8')
        rows.append(row)
        (args.output / 'folds.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        print(json.dumps(row), flush=True)
    expected = {d: sum(r['dataset'] == d for r in selected) for d in set(r['dataset'] for r in selected)}
    summary = {'metrics': summarize(rows, expected, method) if not args.diagnose_only else [],
               'expected_full_dataset_folds': protocol['datasets'], 'this_run_folds': expected,
               'diagnose_only': args.diagnose_only, 'paper_updated': False}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    artifacts = {p.relative_to(args.output).as_posix(): {'size': p.stat().st_size, 'sha256': sha256_file(p)}
                 for p in args.output.rglob('*') if p.is_file()}
    (args.output / 'completed.json').write_text(json.dumps({**config, 'complete': True, 'artifacts': artifacts}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
