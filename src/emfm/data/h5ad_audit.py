"""Bounded-memory sparse H5AD inspection without assigning biological identities."""

from collections import Counter

import h5py
import numpy as np
from scipy import sparse

from emfm.data.sciplex2 import _column, _decode


def _values(table, name):
    if "__categories" in table and name in table["__categories"]:
        categories = _column(table["__categories"][name])
        codes = np.asarray(table[name])
        if not np.issubdtype(codes.dtype, np.integer) or np.any((codes < -1) | (codes >= len(categories))):
            raise ValueError("Legacy categorical codes out of range")
        return [None if i == -1 else categories[i] for i in codes]
    node = table[name]
    if isinstance(node, h5py.Group) and "codes" in node and "categories" in node:
        codes, n = node["codes"][:], len(node["categories"])
        if not np.issubdtype(codes.dtype, np.integer) or np.any((codes < -1) | (codes >= n)):
            raise ValueError("Categorical codes out of range")
    return _column(node)


def _label(value):
    if value is None or isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return "<missing>"
    return str(value)


def _summary(values):
    missing = sum(_label(x) == "<missing>" for x in values)
    present = [x for x in values if _label(x) != "<missing>"]
    if present and all(isinstance(x, (int, float, np.number)) for x in present):
        array = np.asarray(present, dtype=float)
        return {"kind": "numeric", "missing_or_nonfinite": missing,
                "quantiles_0_1_50_99_100": np.quantile(array, [0, .01, .5, .99, 1]).tolist()}
    counts = Counter(_label(x) for x in values)
    return {"kind": "labels", "missing_or_nonfinite": missing, "distinct_including_missing": len(counts),
            "most_common_20": [{"value": label, "cells": n} for label, n in counts.most_common(20)]}


def audit_h5ad(path, chunk_entries=2_000_000, max_joint_labels=5000):
    if chunk_entries < 1 or max_joint_labels < 1:
        raise ValueError("Positive bounded audit sizes required")
    with h5py.File(path, "r") as handle:
        matrix = handle["X"]
        if not isinstance(matrix, h5py.Group):
            raise ValueError("This audit supports sparse CSR/CSC; dense X needs a separate scanner")
        kind = _decode(matrix.attrs.get("encoding-type", ""))
        if kind not in ("csr_matrix", "csc_matrix"):
            raise ValueError("Explicit sparse matrix encoding required")
        raw_shape = np.asarray(matrix.attrs["shape"])
        if raw_shape.shape != (2,) or not np.issubdtype(raw_shape.dtype, np.integer):
            raise ValueError("Sparse shape requires two integer dimensions")
        shape = tuple(int(x) for x in raw_shape)
        if min(shape) < 1:
            raise ValueError("Invalid sparse matrix shape")
        cells, genes = shape
        csr = kind == "csr_matrix"
        primary, secondary = shape if csr else shape[::-1]
        ptr = matrix["indptr"][:]
        nnz = len(matrix["data"])
        if (not np.issubdtype(ptr.dtype, np.integer) or ptr.shape != (primary + 1,)
                or ptr[0] != 0 or ptr[-1] != nnz or np.any(ptr[1:] < ptr[:-1])
                or len(matrix["indices"]) != nnz):
            raise ValueError("Invalid sparse pointers or storage lengths")
        libraries = np.zeros(cells, dtype=np.float64)
        entries = np.zeros(cells, dtype=np.int64)
        nonfinite = negative = fractional = explicit_zeros = 0
        canonical = True
        start = 0
        while start < primary:
            end = min(primary, max(start + 1, int(np.searchsorted(ptr, int(ptr[start]) + chunk_entries, side="right")) - 1))
            left, right = int(ptr[start]), int(ptr[end])
            values, indices = matrix["data"][left:right], matrix["indices"][left:right]
            if (not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values)
                    or not np.issubdtype(indices.dtype, np.integer)
                    or np.any(indices < 0) or np.any(indices >= secondary)):
                raise ValueError("Invalid sparse values or out-of-range indices")
            finite = np.isfinite(values)
            nonfinite += int(np.count_nonzero(~finite))
            negative += int(np.count_nonzero(values < 0))
            fractional += int(np.count_nonzero(finite & (values != np.rint(values))))
            explicit_zeros += int(np.count_nonzero(values == 0))
            cls = sparse.csr_matrix if csr else sparse.csc_matrix
            block_shape = (end - start, genes) if csr else (cells, end - start)
            block = cls((values, indices, ptr[start:end + 1] - left), shape=block_shape)
            canonical &= bool(block.has_canonical_format)
            totals = np.asarray(block.sum(axis=1, dtype=np.float64)).ravel()
            if csr:
                libraries[start:end] = totals
                entries[start:end] = np.diff(ptr[start:end + 1])
            else:
                libraries += totals
                entries += block.getnnz(axis=1)
            start = end
        tables, role_values = {}, {}
        for table_name, expected in (("obs", cells), ("var", genes)):
            table = handle[table_name]
            index = _decode(table.attrs.get("_index", "_index"))
            identifiers = _values(table, index)
            if len(identifiers) != expected:
                raise ValueError("Table index length differs from matrix axis")
            labels = [_label(x) for x in identifiers]
            unique = len(set(labels))
            if table_name == "obs" and (unique != cells or "<missing>" in labels):
                raise ValueError("Observation identifiers must be unique and complete")
            names = [_decode(x) for x in table.attrs.get("column-order", [x for x in table if x not in (index, "__categories")])]
            summaries = {}
            for name in names:
                values = _values(table, name)
                if len(values) != expected:
                    raise ValueError("Table column length differs from matrix axis")
                summaries[name] = _summary(values)
                if table_name == "obs" and name in ("perturbation", "drug", "dose_value", "dose", "cell_line", "cell_type"):
                    role_values[name] = values
            tables[table_name] = {"index_key": index, "unique_index": unique, "index_length": expected,
                                  "index_first_five": labels[:5], "columns": summaries}
        roles = [next((x for x in options if x in role_values), None) for options in
                 (("cell_line", "cell_type"), ("perturbation", "drug"), ("dose_value", "dose"))]
        roles = [x for x in roles if x is not None]
        joint = Counter(tuple(_label(role_values[key][i]) for key in roles) for i in range(cells)) if roles else Counter()
        return {"shape": list(shape), "encoding": kind, "stored_entries": nnz,
                "nonfinite_values": nonfinite, "negative_values": negative, "fractional_values": fractional,
                "explicit_sparse_zeros": explicit_zeros, "canonical_sparse_format": canonical,
                "nonnegative_integer_values": nonfinite == negative == fractional == 0,
                "raw_count_provenance_verified": False,
                "library_size_summary": _summary(libraries), "stored_entries_per_cell_summary": _summary(entries),
                "zero_library_cells": int(np.count_nonzero(libraries == 0)), "tables": tables,
                "candidate_joint_columns_not_verified_identities": roles,
                "joint_label_count": len(joint), "joint_rows_truncated": len(joint) > max_joint_labels,
                "joint_cells_including_missing": sum(joint.values()),
                "candidate_joint_counts": [{**dict(zip(roles, key)), "cells": n}
                                           for key, n in joint.most_common(max_joint_labels)],
                "scope": "Count storage and observed labels only; no author QC, identity/units/replicate proof or training"}
