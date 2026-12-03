"""Extract a source-verified mechanism panel and record human RNA diagnostics in Slurm."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata-dir', type=Path, required=True)
    parser.add_argument('--configuration', type=Path, default=Path('configs/sciplex3-cohort.json'))
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real cohort extraction requires Slurm')
    if Path(args.run_id).name != args.run_id or args.run_id in ('.', '..'):
        parser.error('run-id must be a directory basename')
    import h5py
    import numpy as np
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.data.external_cohort import select_panel_records, human_rna_quality
    from emfm.data.h5ad_audit import _values
    from emfm.data.h5ad_rows import read_csr_rows
    from emfm.data.sciplex2 import _decode

    started = time.perf_counter()
    commit = os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    configuration_bytes = args.configuration.read_bytes()
    settings = json.loads(configuration_bytes)
    if settings['time_hours'] != 24:
        raise ValueError('This extraction contract supports the separate 24h cohort only')
    metadata = json.loads((args.metadata_dir / 'completed.json').read_text())
    status = json.loads(Path(f"logs/job-{metadata['job_id']}-status.json").read_text())
    if status['exit_code'] != 0 or status['source_commit'] != metadata['commit']:
        raise ValueError('Completed metadata audit and independent successful source exit required')
    source_records = args.metadata_dir / 'cohort_24h.jsonl.gz'
    if sha256_file(source_records) != metadata['cohort_observed_sha256']:
        raise ValueError('Source cohort bytes differ from completed identity audit')
    path = Path('data/external-validation/sciplex3_13350497/SrivatsanTrapnell2020_sciplex3.h5ad')
    if sha256_file(path) != metadata['matrix_observed_sha256']:
        raise ValueError('Count matrix differs from the identity-verified source')
    with gzip.open(source_records, 'rt', encoding='utf-8') as handle:
        selected, panel_exclusions = select_panel_records(
            (json.loads(line) for line in handle), settings['catalog_numbers'], settings['cell_lines'],
            settings['measured_doses_nm'])
    with h5py.File(path, 'r') as handle:
        var, obs = handle['var'], handle['obs']
        if _decode(var.attrs.get('_index', '')) != 'gene_symbol':
            raise ValueError('Declared source gene-symbol index required')
        all_symbols = np.asarray(_values(var, 'gene_symbol'), dtype=str)
        all_ensembl = np.asarray(_values(var, 'ensembl_id'), dtype=str)
        original_var = np.flatnonzero(np.char.startswith(all_ensembl, 'ENSG'))
        cell_ids = _values(obs, _decode(obs.attrs.get('_index', '_index')))
        rows = np.asarray([r['h5ad_row'] for r in selected], dtype=np.int64)
        if not len(original_var) or np.any(rows >= len(cell_ids)):
            raise ValueError('Source rows or human genes are absent')
        if any(str(cell_ids[int(row)]) != r['cell_id'] for row, r in zip(rows, selected, strict=True)):
            raise ValueError('Selected cell ID and count-matrix row do not match')
    symbols, ensembl = all_symbols[original_var], all_ensembl[original_var]
    counts = read_csr_rows(path, rows, columns=original_var)
    quality = human_rna_quality(counts, symbols, **settings['pilot_qc_sensitivity'])
    primary = quality['primary_rna_pass']
    if not primary.any():
        raise ValueError('Selected source panel contains no positive human libraries')
    output = Path('runs/validation-cohorts') / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    config = {'schema_version': 1, 'commit': commit, 'job_id': os.environ['SLURM_JOB_ID'],
              'configuration': settings, 'configuration_sha256': hashlib.sha256(configuration_bytes).hexdigest(),
              'metadata_dir': str(args.metadata_dir), 'metadata_job_id': metadata['job_id'],
              'metadata_cohort_sha256': metadata['cohort_observed_sha256'],
              'matrix_observed_sha256': metadata['matrix_observed_sha256'],
              'primary_rna_policy': 'Preserve author identity/hash QC; require only positive human library',
              'scope': 'Cohort extraction and diagnostics only; condition eligibility/model protocol not frozen'}
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    groups, units = defaultdict(Counter), defaultdict(set)
    retained = 0
    with gzip.open(output / 'all_rna_qc.jsonl.gz', 'wt', encoding='utf-8') as all_records:
        with gzip.open(output / 'cohort.jsonl.gz', 'wt', encoding='utf-8') as accepted_records:
            for i, record in enumerate(selected):
                values = {key: (bool(value[i]) if value.dtype.kind == 'b' else
                                int(value[i]) if value.dtype.kind in 'iu' else
                                float(value[i]) if np.isfinite(value[i]) else None)
                          for key, value in quality.items()}
                complete = {**record, **values, 'accepted': bool(primary[i]),
                            'cohort_row': retained if primary[i] else None}
                all_records.write(json.dumps(complete, allow_nan=False) + '\n')
                key = tuple(record[k] for k in ('cell_line', 'catalog_number', 'dose_encoded', 'replicate'))
                groups[key]['source_identity_cells'] += 1
                groups[key]['primary_rna_cells'] += int(primary[i])
                groups[key]['pilot_qc_sensitivity_cells'] += int(quality['pilot_qc_sensitivity_pass'][i])
                if primary[i]:
                    accepted_records.write(json.dumps(complete, allow_nan=False) + '\n')
                    units[key].add(record['culture_unit'])
                    retained += 1
    sparse.save_npz(output / 'counts.npz', counts[primary])
    np.savez_compressed(output / 'genes.npz', symbols=symbols, ensembl_ids=ensembl,
                        original_var_indices=original_var)
    audit = {'source_identity_selected_cells': len(selected), 'primary_rna_cells': retained,
             'zero_human_library_excluded': int((~primary).sum()),
             'pilot_qc_sensitivity_cells': int(quality['pilot_qc_sensitivity_pass'].sum()),
             'panel_exclusion_counts': panel_exclusions,
             'groups': [{**dict(zip(('cell_line', 'catalog_number', 'dose_encoded', 'replicate'), key)),
                         **dict(value), 'source_culture_units': len(units[key])}
                        for key, value in sorted(groups.items())],
             'scope': config['scope']}
    (output / 'audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False))
    artifacts = {name: {'size': (output / name).stat().st_size, 'sha256': sha256_file(output / name)}
                 for name in ('counts.npz', 'genes.npz', 'cohort.jsonl.gz', 'all_rna_qc.jsonl.gz', 'audit.json')}
    completed = {'schema_version': 1, 'commit': commit, 'job_id': os.environ['SLURM_JOB_ID'],
                 'config_sha256': sha256_file(output / 'config.json'), 'counts_shape': [retained, len(symbols)],
                 'metadata_job_id': metadata['job_id'], 'matrix_observed_sha256': metadata['matrix_observed_sha256'],
                 'artifacts': artifacts, 'seconds': time.perf_counter() - started, 'scope': config['scope']}
    (output / 'completed.json').write_text(json.dumps(completed, indent=2))
    print(json.dumps(completed), flush=True)


if __name__ == '__main__':
    main()
