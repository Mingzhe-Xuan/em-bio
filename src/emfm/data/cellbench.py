"""Exact sample/gene axes and source RNA-fraction annotations for CellBench CSVs."""

from collections import Counter
import csv
import gzip
from itertools import chain
import re

import numpy as np
from scipy import sparse


COMPONENTS = ('H1975', 'H2228', 'HCC827')


def _indexed_csv_rows(handle):
    reader = csv.reader(handle)
    try:
        header, first = next(reader), next(reader)
    except StopIteration as error:
        raise ValueError('Nonempty indexed CSV header and data required') from error
    if len(first) == len(header) + 1:
        fields, mode = header, 'R omitted row-name header'
    elif len(first) == len(header):
        fields, mode = header[1:], 'explicit row-name header'
    else:
        raise ValueError('Indexed CSV first-row width must match explicit or omitted index header')
    if not fields or len(set(fields)) != len(fields) or any(not x for x in fields):
        raise ValueError('Unique explicit data-column identities required')
    return fields, chain([first], reader), mode


def read_cellbench_pair(count_path, metadata_path):
    metadata = {}
    with gzip.open(metadata_path, 'rt', encoding='utf-8-sig', newline='') as handle:
        fields, reader, metadata_format = _indexed_csv_rows(handle)
        for row in reader:
            if len(row) != len(fields) + 1 or not row[0] or row[0] in metadata:
                raise ValueError('Unique complete metadata sample IDs and rows required')
            metadata[row[0]] = dict(zip(fields, row[1:]))
    values, columns, pointers, genes, gene_set = [], [], [0], [], set()
    with gzip.open(count_path, 'rt', encoding='utf-8-sig', newline='') as handle:
        cells, reader, count_format = _indexed_csv_rows(handle)
        if (not cells or len(set(cells)) != len(cells) or any(not x for x in cells)
                or set(cells) != set(metadata)):
            raise ValueError('Exact unique count/metadata cell IDs required')
        for row in reader:
            if len(row) != len(cells) + 1 or not row[0] or row[0] in gene_set:
                raise ValueError('Unique complete gene identities and count rows required')
            numeric = np.asarray(row[1:], dtype=np.float64)
            if (not np.isfinite(numeric).all() or np.any(numeric < 0)
                    or np.any(numeric != np.rint(numeric)) or np.any(numeric > 2**53)):
                raise ValueError('Finite nonnegative exact integer count representation required')
            nonzero = np.flatnonzero(numeric)
            values.extend(numeric[nonzero]); columns.extend(nonzero); pointers.append(len(values))
            genes.append(row[0]); gene_set.add(row[0])
    if not genes:
        raise ValueError('Nonempty source gene axis required')
    counts = sparse.csr_matrix((np.asarray(values), np.asarray(columns, dtype=np.int32),
        np.asarray(pointers, dtype=np.int64)), shape=(len(genes), len(cells))).T.tocsr()
    gene_ids = np.asarray(genes, dtype=str)
    ercc = np.asarray([re.fullmatch(r'ERCC-\d{5}', gene.upper()) is not None for gene in genes])
    fractions = np.full((len(cells), len(COMPONENTS)), np.nan)
    records = []
    for index, cell in enumerate(cells):
        record = {'cell_id': cell, 'source_metadata': metadata[cell]}; records.append(record)
        for k, component in enumerate(COMPONENTS):
            try:
                fractions[index, k] = float(metadata[cell].get(component + '_prop', 'NA'))
            except ValueError:
                pass
    valid = (np.isfinite(fractions).all(axis=1) & (fractions >= 0).all(axis=1)
             & (fractions <= 1).all(axis=1) & (np.abs(fractions.sum(axis=1) - 1) <= 1e-6))
    libraries = np.asarray(counts.sum(axis=1)).ravel()
    groups = Counter(tuple(float(x) for x in row) for row in fractions[valid])
    inventory = {}
    for field in fields:
        observed = sorted({metadata[cell][field] for cell in cells})
        inventory[field] = {'unique_values': len(observed), 'values_or_first_three': observed if len(observed) <= 20 else observed[:3]}
    audit = {'cells': len(cells), 'genes': len(genes), 'nonzero_counts': counts.nnz,
             'csv_index_formats': {'counts': count_format, 'metadata': metadata_format},
             'count_representation': 'finite nonnegative integer-like author CSV, not independent raw-read reconstruction',
             'zero_library_cells_retained': int(np.sum(libraries == 0)),
             'library_min_median_max': [float(libraries.min()), float(np.median(libraries)), float(libraries.max())],
             'standard_ercc_gene_ids': int(ercc.sum()),
             'gene_id_format_counts': dict(Counter('standard_ERCC' if flag else
                 'Ensembl_like_human' if re.fullmatch(r'ENSG\d+(\.\d+)?', gene) else 'other_identifier'
                 for gene,flag in zip(genes,ercc))),
             'gene_id_first_five': genes[:5], 'source_metadata_inventory': inventory,
             'fraction_component_order': list(COMPONENTS), 'valid_fraction_rows': int(valid.sum()),
             'invalid_or_missing_fraction_rows': int((~valid).sum()),
             'composition_groups': [{'fractions': list(key), 'samples': n} for key, n in sorted(groups.items())],
             'pure_reference_samples_by_component': {component: int(np.sum(valid & np.all(
                 np.isclose(fractions, np.eye(len(COMPONENTS))[k], atol=1e-6, rtol=0), axis=1)))
                 for k, component in enumerate(COMPONENTS)},
             'count_and_fraction_contract_satisfied': bool(valid.all() and np.all(libraries > 0)),
             'rna_mass_calibration_verified': False,
             'scope': 'Source counts and RNA mixture labels only; read/RNA/cell fraction equivalence and model accuracy not established'}
    return counts, gene_ids, ercc, fractions, valid, records, audit
