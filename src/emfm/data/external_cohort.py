"""Source-verified external-panel selection and human RNA diagnostics."""

from collections import Counter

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
