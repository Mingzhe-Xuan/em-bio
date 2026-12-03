"""Audit gene prefixes and verify selected CSR extraction against raw HDF rows."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix-audit', required=True, type=Path)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real matrix/gene integration audit requires Slurm')
    if Path(args.run_id).name != args.run_id or args.run_id in ('.', '..'):
        parser.error('run-id must be a directory basename')
    import h5py
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.h5ad_audit import _values
    from emfm.data.h5ad_rows import read_csr_rows

    started = time.perf_counter()
    commit = os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    audit = json.loads(args.matrix_audit.read_text())
    status = json.loads(Path(f"logs/job-{audit['job_id']}-status.json").read_text())
    if status['exit_code'] != 0 or status['source_commit'] != audit['commit']:
        raise ValueError('Independent successful matrix audit required')
    asset = json.loads(Path('configs/external-validation-data.json').read_text())['datasets'][audit['dataset']]
    path = Path('data/external-validation') / audit['dataset'] / asset['filename']
    if path.stat().st_size != asset['size'] or sha256_file(path) != audit['observed_sha256']:
        raise ValueError('Exact complete matrix bytes required')
    cells, genes = audit['shape']
    rows = np.asarray(list(dict.fromkeys([cells - 1, 0, cells // 2, min(1, cells - 1),
                                         min(999, cells - 1)])), dtype=np.int64)
    samples = read_csr_rows(path, rows)
    checks = []
    with h5py.File(path, 'r') as handle:
        identifiers = _values(handle['var'], 'ensembl_id')
        if len(identifiers) != genes or any(not isinstance(value, str) or not value for value in identifiers):
            raise ValueError('Complete Ensembl IDs matching the matrix are required')
        prefix = ['ENSG' if value.startswith('ENSG') else
                  'ENSMUSG' if value.startswith('ENSMUSG') else 'other' for value in identifiers]
        human = np.flatnonzero(np.asarray(prefix) == 'ENSG')
        if not len(human):
            raise ValueError('No explicit human gene IDs')
        annotated_counts = _values(handle['obs'], 'ncounts') if 'ncounts' in handle['obs'] else None
        x = handle['X']
        for position, row in enumerate(rows):
            left, right = int(x['indptr'][row]), int(x['indptr'][row + 1])
            values, indices = x['data'][left:right], x['indices'][left:right]
            reference = np.bincount(indices, weights=values, minlength=genes)
            actual = samples.getrow(position).toarray().ravel()
            if not np.array_equal(reference, actual):
                raise ValueError('Selected-row reader differs from independent raw extraction')
            total = float(reference.sum())
            checks.append({'h5ad_row': int(row), 'full_umis': total,
                           'human_umis': float(reference[human].sum()),
                           'raw_extraction_exact': True,
                           'library_matches_obs_ncounts': None if annotated_counts is None else
                           bool(total == float(annotated_counts[row]))})
    human_samples = read_csr_rows(path, rows, columns=human)
    if (human_samples != samples[:, human]).nnz:
        raise ValueError('Explicit human-column extraction differs')
    output = Path('runs/validation-gene-audit') / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    result = {'commit': commit, 'job_id': os.environ['SLURM_JOB_ID'], 'dataset': audit['dataset'],
              'matrix_observed_sha256': audit['observed_sha256'], 'matrix_audit_job_id': audit['job_id'],
              'gene_prefix_counts': dict(Counter(prefix)), 'unique_ensembl_ids': len(set(identifiers)),
              'human_columns': len(human), 'sample_rows': checks, 'human_column_extraction_exact': True,
              'seconds': time.perf_counter() - started,
              'scope': 'Gene-prefix inventory and five-row extraction only; no population UMI coverage, biological QC or model results'}
    (output / 'completed.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
