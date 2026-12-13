"""Slurm-only full-fold verification and aggregation of frozen DSSC jobs."""
import argparse
import json
import os
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['runs-root', 'input', 'input-status', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--fit-source', required=True)
    parser.add_argument('--protocol', type=Path, default=Path('configs/dssc-comparison-v1.json'))
    parser.add_argument('--suffix', default='-v1')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual score verification and aggregation require Slurm')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_bundle, validated_method_run
    from emfm.evaluation.dssc_baseline.summary import summarize_readouts
    from emfm.models.deconvolution_baselines import fraction_mse

    protocol = json.loads(args.protocol.read_text())
    spec = protocol['input']
    if sha256_file(args.input_status) != spec['status_sha256']:
        raise ValueError('Original input receipt changed')
    index, _ = validated_bundle(args.input, args.input_status, spec['source'], spec['manifest_sha256'])
    index = [r for r in index if r['dataset'] in protocol['datasets']]
    rows, parents, efficiency = [], [], []
    for item in index:
        folder = args.runs_root / (item['directory'] + args.suffix)
        manifest = json.loads((folder / 'completed.json').read_text())
        receipt = Path('logs/job-' + manifest['job_id'] + '-status.json')
        validated_method_run(folder, receipt, args.fit_source, sha256_file(folder / 'completed.json'))
        if (manifest['protocol_sha256'] != sha256_file(args.protocol) or
                manifest['input_manifest_sha256'] != spec['manifest_sha256'] or manifest['diagnose_only']):
            raise ValueError('Fixed fitting protocol and input provenance required')
        records = json.loads((folder / 'folds.json').read_text())
        if len(records) != 1 or records[0]['directory'] != item['directory']:
            raise ValueError('One exact original fold per producer required')
        row = records[0]
        anchor_settings = protocol.get('biological_reference_anchors', {})
        if item['dataset'] in anchor_settings.get('datasets', []):
            adaptation = row.get('input_adaptation', {})
            audit = item['original_case_audit']
            if (not adaptation.get('enabled') or adaptation['derived_anchor_rows'] != anchor_settings['count']
                    or adaptation['additional_evaluation_units'] != 0 or adaptation['original_query_rows'] != 1
                    or adaptation['heldout_donor'] != audit['donor']
                    or audit['donor'] in adaptation['complete_reference_donors']
                    or not set(adaptation['complete_reference_donors']).issubset(audit['source_donors'])):
                raise ValueError('Exact reference-only biological anchor provenance required')
        if 'readouts' in row:
            with np.load(folder / (item['directory'] + '-predictions.npz'), allow_pickle=False) as z:
                with np.load(args.input / item['directory'] / 'evaluation.npz', allow_pickle=False) as original:
                    if not np.array_equal(z['truth'], original['truth']) or not np.array_equal(z['groups'], original['groups']):
                        raise ValueError('Original evaluation rows and labels must remain unchanged')
                for readout in ['full-rna', 'author-p', 'selected-rna']:
                    if len(z['raw_' + readout]) != len(item['query_ids']):
                        raise ValueError('Derived anchors must not become evaluation or calibration rows')
                    error = fraction_mse(z['calibrated_' + readout], z['truth'], z['groups'])
                    if abs(error - row['readouts'][readout]['calibrated_MSE']) > 1e-12:
                        raise ValueError('Stored prediction does not replay its exact score')
        rows.append(row)
        parents.append({'job_id': manifest['job_id'], 'source_commit': manifest['source_commit'],
                        'directory': item['directory'], 'manifest_sha256': sha256_file(folder / 'completed.json'),
                        'status_sha256': sha256_file(receipt)})
        resource = folder / item['directory'] / 'R-resource.txt'
        peak = None
        if resource.exists():
            match = re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)', resource.read_text())
            if match: peak = int(match[1])
        efficiency.append({'directory': item['directory'], 'qualified': row['qualified'],
                           'fit_seconds': row.get('fit_seconds'), 'native': row.get('native'),
                           'native_R_peak_rss_kib': peak})
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {'metrics': summarize_readouts(rows, protocol['datasets']),
               'parents': parents, 'efficiency': efficiency, 'paper_updated': False,
               'input_manifest_sha256': spec['manifest_sha256'], 'protocol_sha256': sha256_file(args.protocol)}
    for name, data in [('folds.json', rows), ('summary.json', summary)]:
        (args.output / name).write_text(json.dumps(data, indent=2), encoding='utf-8')
    record = {'complete': True, 'job_id': os.environ['SLURM_JOB_ID'],
              'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT'], 'fit_source_commit': args.fit_source,
              'diagnose_only': False, 'protocol_sha256': sha256_file(args.protocol),
              'artifacts': {p.name: {'size': p.stat().st_size, 'sha256': sha256_file(p)} for p in args.output.iterdir()}}
    (args.output / 'completed.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
