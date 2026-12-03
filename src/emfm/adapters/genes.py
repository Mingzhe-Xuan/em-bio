"""Explicit gene ordering and auditable missing-feature handling."""

import numpy as np
from scipy import sparse


def _names(values, kind):
    values = tuple(values)
    if not values or any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError(f"{kind} gene names must be nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{kind} gene names must be unique; resolve ambiguity explicitly")
    return values


def resolve_gene_symbols(index, *, index_name=None, column=None):
    """Read declared AnnData symbols without confusing its index with a column."""
    index = tuple(index)
    if column is not None:
        names = _names(column, "Symbol column")
        if len(names) != len(index):
            raise ValueError("Symbol column and feature index lengths differ")
        if index_name == "gene_symbol" and index != names:
            raise ValueError("Gene-symbol index and column conflict")
        return names
    if index_name != "gene_symbol":
        raise ValueError("No declared gene_symbol column or index")
    return _names(index, "Symbol index")


class GeneAlignment:
    """Plan an exact, ordered join, with optional reviewed name mappings.

    ``source_for_target`` maps model names to explicitly chosen source names.
    It never combines columns or resolves aliases by string manipulation.
    Unmatched model genes raise unless zero-padding is explicitly requested.
    """

    def __init__(self, source_genes, target_genes, *, source_for_target=None,
                 allow_missing=False):
        self.source_genes = _names(source_genes, "Source")
        self.target_genes = _names(target_genes, "Target")
        mapping = dict(source_for_target or {})
        unknown_targets = set(mapping) - set(self.target_genes)
        if unknown_targets:
            raise ValueError(f"Name mappings contain unknown targets: {sorted(unknown_targets)}")
        lookup = {name: i for i, name in enumerate(self.source_genes)}
        indices, renamed = [], []
        used = set()
        for target in self.target_genes:
            source = mapping.get(target, target)
            if target in lookup and source != target:
                raise ValueError(f"Mapping would override an exact match for {target!r}")
            if target in mapping and source not in lookup:
                raise ValueError(f"Mapped source gene is absent: {source!r}")
            index = lookup.get(source, -1)
            if index >= 0:
                if index in used:
                    raise ValueError(f"Source column would be reused: {source!r}")
                used.add(index)
                if source != target:
                    renamed.append((target, source))
            indices.append(index)
        self.source_indices = np.asarray(indices, dtype=np.int64)
        self.source_indices.flags.writeable = False
        self.missing_genes = tuple(
            target for target, index in zip(self.target_genes, indices) if index < 0)
        self.renamed_genes = tuple(renamed)
        if self.missing_genes and not allow_missing:
            raise ValueError(f"Missing {len(self.missing_genes)} model genes; "
                             "zero-padding requires allow_missing=True")

    def apply(self, matrix):
        """Reorder gene columns; preserve cell order, values and sparse storage."""
        is_sparse = sparse.issparse(matrix)
        if not is_sparse:
            matrix = np.asarray(matrix)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.source_genes):
            raise ValueError("Expression matrix width must match the source gene list")
        matched = self.source_indices >= 0
        if is_sparse:
            target_indices = np.flatnonzero(matched)
            projector = sparse.csr_matrix(
                (np.ones(len(target_indices), dtype=matrix.dtype),
                 (self.source_indices[matched], target_indices)),
                shape=(len(self.source_genes), len(self.target_genes)))
            return (sparse.csr_matrix(matrix) @ projector).tocsr()
        aligned = np.zeros((len(matrix), len(self.target_genes)), dtype=matrix.dtype)
        aligned[:, matched] = matrix[:, self.source_indices[matched]]
        return aligned

    def report(self):
        return {
            "source_genes": len(self.source_genes),
            "target_genes": len(self.target_genes),
            "matched_genes": int(np.sum(self.source_indices >= 0)),
            "renamed_genes": [dict(target=t, source=s) for t, s in self.renamed_genes],
            "zero_padded_genes": list(self.missing_genes),
            "policy": "exact names plus explicit one-to-one mappings; no aggregation",
        }
