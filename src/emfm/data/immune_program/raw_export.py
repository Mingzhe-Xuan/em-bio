"""Validate an R sparse export without changing units, labels or row order."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def load_kang_export(directory, plan):
    directory = Path(directory)
    table = pd.read_csv(directory / 'r-summary.tsv', sep='\t', dtype=str)
    if list(table.columns) != ['key', 'value'] or table['key'].duplicated().any():
        raise ValueError('Unique exact R export summary required')
    summary = dict(zip(table['key'], table['value']))
    genes, cells = int(summary['genes']), int(summary['cells'])
    if genes != plan['expected_genes'] or cells != plan['expected_cells'] or summary['sparse_class'] != 'dgCMatrix':
        raise ValueError('Predeclared sparse source dimensions and class required')
    values = np.fromfile(directory / 'counts-data-f64.bin', dtype='<f8')
    indices = np.fromfile(directory / 'counts-indices-i32.bin', dtype='<i4')
    indptr = np.fromfile(directory / 'counts-indptr-i32.bin', dtype='<i4')
    if (len(values) != len(indices) or indptr.shape != (cells+1,) or indptr[0] != 0 or indptr[-1] != len(values)
            or np.any(np.diff(indptr) < 0) or np.any(indices < 0) or np.any(indices >= genes)
            or not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.floor(values))
            or (len(values) and values.max() > np.iinfo(np.int64).max)):
        raise ValueError('Exact finite nonnegative integer CSC buffers and bounds required')
    # The same buffers transpose genes-by-cells CSC into cells-by-genes CSR.
    matrix = sparse.csr_matrix((values.astype(np.int64), indices, indptr), shape=(cells, genes))
    if not matrix.has_canonical_format:
        raise ValueError('Canonical nonduplicate source sparse indices required')
    metadata = pd.read_csv(directory / 'metadata.csv.gz')
    gene_metadata = pd.read_csv(directory / 'genes.csv.gz', dtype={'ENSEMBL': str, 'SYMBOL': str})
    if (len(metadata) != cells or len(gene_metadata) != genes or 'cell_position' not in metadata
            or 'gene_position' not in gene_metadata or not np.array_equal(metadata['cell_position'], np.arange(cells))
            or not np.array_equal(gene_metadata['gene_position'], np.arange(genes))
            or not all(name in metadata for name in plan['required_metadata_fields'])
            or not {'ENSEMBL', 'SYMBOL'} <= set(gene_metadata.columns)):
        raise ValueError('Original positional cell/gene axes and declared metadata required')
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    field_counts = {}
    for field in plan['required_metadata_fields']:
        field_counts[field] = [{'value': str(key), 'cells': int(value)}
                               for key, value in metadata[field].value_counts(dropna=False).items()]
    groups = []
    for key, frame in metadata.groupby(plan['required_metadata_fields'], observed=True, dropna=False):
        groups.append({'group': {name: str(value) for name, value in zip(plan['required_metadata_fields'], key)}, 'cells': len(frame)})
    audit = {'genes': genes, 'cells': cells, 'stored_nonzeros': int(matrix.nnz), 'zero_libraries': int((totals == 0).sum()),
             'library_UMI_minimum': int(totals.min()), 'library_UMI_maximum': int(totals.max()),
             'counts_integer': True, 'matrix_orientation': 'cells_by_genes', 'r_version': summary['r_version'],
             'metadata_fields': list(metadata.columns), 'field_value_counts': field_counts, 'metadata_groups': groups,
             'missing_metadata': {name: int(metadata[name].isna().sum()) for name in plan['required_metadata_fields']},
             'filters_applied': False, 'model_fitted': False, 'physical_bulk_truth': False}
    return matrix, metadata, gene_metadata, audit
