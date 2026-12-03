"""Source-verified external-panel selection and human RNA diagnostics."""

from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import sparse


def select_panel_records(records, catalog_numbers, cell_lines, measured_doses=(0, 10, 100, 1000, 10000)):
    catalogs, lines, doses = set(catalog_numbers), set(cell_lines), set(measured_doses)
    if not catalogs or not lines or 'S0000' in catalogs or 0 not in doses:
        raise ValueError('Explicit non-control catalog panel, cell lines and zero-dose support required')
    selected, reasons, ids, rows = [], Counter(), set(), set()
    for record in records:
        if record.get('cell_line') not in lines or record.get('catalog_number') not in catalogs | {'S0000'}:
            reasons['outside_panel'] += 1
            continue
        if record.get('time') != 24:
            reasons['not_24h'] += 1
            continue
        if any(record.get(field) is not True for field in ('identity_verified', 'hash_qc_pass', 'eligible_24h')):
            reasons['unverified_identity_or_hash'] += 1
            continue
        if record.get('dose_unit') != 'nM' or record.get('physical_dose_unit_verified') is not True:
            reasons['unverified_units'] += 1
            continue
        dose = record.get('dose_encoded')
        if dose not in doses:
            raise ValueError('Unexpected dose in selected source panel')
        control = record['catalog_number'] == 'S0000'
        if control != (record.get('vehicle') is True) or control != (dose == 0) or control != (record.get('drug') == 'control'):
            raise ValueError('Source vehicle, catalog, dose and control label conflict')
        row, cell = record.get('h5ad_row'), record.get('cell_id')
        if (not isinstance(row, int) or isinstance(row, bool) or row < 0
                or not isinstance(cell, str) or not cell or cell == 'NA'):
            raise ValueError('Exact nonnegative matrix row and complete cell ID required')
        if row in rows or cell in ids:
            raise ValueError('Duplicate selected source row or cell ID')
        if not record.get('culture_unit') or not record.get('replicate'):
            raise ValueError('Selected experimental-unit identity is incomplete')
        rows.add(row); ids.add(cell)
        selected.append(dict(record))
    if not selected:
        raise ValueError('No verified 24h source records in selected panel')
    selected.sort(key=lambda x: x['h5ad_row'])
    return selected, dict(reasons)


def human_rna_quality(counts, symbols, *, min_human_umis=500, min_human_genes=500, max_percent_mito=20):
    symbols = tuple(symbols)
    if (not symbols or len(set(symbols)) != len(symbols)
            or any(not isinstance(x, str) or not x for x in symbols)):
        raise ValueError('Unique explicit human gene symbols required')
    if (not np.isfinite([min_human_umis, min_human_genes, max_percent_mito]).all()
            or min_human_umis < 0 or min_human_genes < 0 or not 0 <= max_percent_mito <= 100):
        raise ValueError('Invalid RNA sensitivity thresholds')
    counts = sparse.csr_matrix(counts, copy=True)
    if (counts.shape[1] != len(symbols) or not np.isfinite(counts.data).all()
            or np.iscomplexobj(counts.data) or np.any(counts.data < 0)):
        raise ValueError('Finite nonnegative counts must match the human gene axis')
    counts.sum_duplicates(); counts.eliminate_zeros()
    total = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    detected = counts.getnnz(axis=1)
    mitochondrial = np.asarray([x.startswith('MT-') for x in symbols])
    mito = np.asarray(counts[:, mitochondrial].sum(axis=1, dtype=np.float64)).ravel()
    percent = np.divide(100 * mito, total, out=np.full(len(total), np.nan), where=total > 0)
    primary = total > 0
    sensitivity = (primary & (total >= min_human_umis) & (detected >= min_human_genes)
                   & (percent <= max_percent_mito))
    return {'human_umis': total, 'human_genes': detected, 'human_percent_mito': percent,
            'primary_rna_pass': primary, 'pilot_qc_sensitivity_pass': sensitivity}


def load_prepared_cohort(directory):
    """Load only a complete, independently successful and byte-verified cohort."""
    from emfm.data.download import sha256_file

    directory = Path(directory)
    completed = json.loads((directory / 'completed.json').read_text())
    config = json.loads((directory / 'config.json').read_text())
    status = json.loads(Path(f"logs/job-{completed['job_id']}-status.json").read_text())
    if (completed['schema_version'] != 1 or config['schema_version'] != 1
            or config['commit'] != completed['commit'] or config['job_id'] != completed['job_id']
            or status['exit_code'] != 0 or status['source_commit'] != completed['commit']
            or sha256_file(directory / 'config.json') != completed['config_sha256']):
        raise ValueError('Exact schema/config and independent successful cohort exit required')
    expected = {'counts.npz', 'genes.npz', 'cohort.jsonl.gz', 'all_rna_qc.jsonl.gz', 'audit.json'}
    if set(completed['artifacts']) != expected:
        raise ValueError('Complete cohort artifact set required')
    for name, artifact in completed['artifacts'].items():
        path = directory / name
        if path.stat().st_size != artifact['size'] or sha256_file(path) != artifact['sha256']:
            raise ValueError('Cohort artifact integrity failed: ' + name)
    counts = sparse.load_npz(directory / 'counts.npz')
    with np.load(directory / 'genes.npz', allow_pickle=False) as archive:
        genes = {key: archive[key] for key in archive.files}
    if (not sparse.isspmatrix_csr(counts) or list(counts.shape) != completed['counts_shape']
            or not np.isfinite(counts.data).all() or np.iscomplexobj(counts.data)
            or np.any(counts.data < 0) or np.any(np.asarray(counts.sum(axis=1)).ravel() <= 0)):
        raise ValueError('Cohort count matrix contract failed')
    if set(genes) != {'symbols', 'ensembl_ids', 'original_var_indices'}:
        raise ValueError('Explicit cohort gene axes required')
    symbols, ensembl, indices = (genes[k] for k in ('symbols', 'ensembl_ids', 'original_var_indices'))
    if (any(x.ndim != 1 or len(x) != counts.shape[1] for x in genes.values())
            or symbols.dtype.kind not in 'US' or ensembl.dtype.kind not in 'US'
            or len(set(symbols)) != len(symbols) or any(not x for x in symbols)
            or not all(str(x).startswith('ENSG') for x in ensembl)
            or not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0)
            or len(np.unique(indices)) != len(indices)):
        raise ValueError('Human gene identity/order contract failed')
    with gzip.open(directory / 'cohort.jsonl.gz', 'rt', encoding='utf-8') as handle:
        records = [json.loads(line) for line in handle]
    if (len(records) != counts.shape[0] or not records
            or [r['cohort_row'] for r in records] != list(range(len(records)))
            or any(r.get('accepted') is not True or r.get('primary_rna_pass') is not True for r in records)
            or any(not isinstance(r.get('cell_id'), str) or not r['cell_id'] for r in records)
            or any(not isinstance(r.get('h5ad_row'), int) or isinstance(r['h5ad_row'], bool)
                   or r['h5ad_row'] < 0 for r in records)
            or len({r['cell_id'] for r in records}) != len(records)
            or len({r['h5ad_row'] for r in records}) != len(records)):
        raise ValueError('Cohort cell/row identity contract failed')
    return counts, genes, records, config, completed
