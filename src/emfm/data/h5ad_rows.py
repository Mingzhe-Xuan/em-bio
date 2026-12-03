"""Read selected CSR rows with bounded scratch storage, preserving requested order."""

import h5py
import numpy as np
from scipy import sparse

from emfm.data.sciplex2 import _decode


def _indices(values, limit, name):
    values = np.asarray(values)
    if (values.ndim != 1 or not len(values) or not np.issubdtype(values.dtype, np.integer)
            or np.any(values < 0) or np.any(values >= limit) or len(np.unique(values)) != len(values)):
        raise ValueError(f'{name} require nonempty unique integer indices inside the matrix')
    return values.astype(np.int64, copy=False)


def read_csr_rows(path, rows, *, columns=None, chunk_entries=2_000_000):
    """Scratch holds one bounded span; assembly also needs the selected output.

    A single row larger than the budget is read whole. Values are preserved;
    no normalization, gene aliases, feature selection or QC is fitted here.
    """
    if chunk_entries < 1 or int(chunk_entries) != chunk_entries:
        raise ValueError('A positive integer entry budget is required')
    with h5py.File(path, 'r') as handle:
        x = handle['X']
        if not isinstance(x, h5py.Group) or _decode(x.attrs.get('encoding-type', '')) != 'csr_matrix':
            raise ValueError('Explicit CSR storage is required for selected-row reads')
        raw_shape = np.asarray(x.attrs['shape'])
        if raw_shape.shape != (2,) or not np.issubdtype(raw_shape.dtype, np.integer) or np.any(raw_shape <= 0):
            raise ValueError('Positive integer matrix shape required')
        shape = tuple(int(value) for value in raw_shape)
        selected = _indices(rows, shape[0], 'Rows')
        columns = None if columns is None else _indices(columns, shape[1], 'Columns')
        ptr = x['indptr'][:]
        total = len(x['data'])
        if (not np.issubdtype(ptr.dtype, np.integer) or ptr.shape != (shape[0] + 1,)
                or ptr[0] != 0 or ptr[-1] != total or np.any(ptr[1:] < ptr[:-1])
                or len(x['indices']) != total):
            raise ValueError('Invalid CSR pointers or storage lengths')
        order = np.argsort(selected)
        sorted_rows = selected[order]
        blocks, position = [], 0
        while position < len(sorted_rows):
            start = int(sorted_rows[position])
            boundary = max(start + 1, int(np.searchsorted(ptr, int(ptr[start]) + chunk_entries,
                                                         side='right')) - 1)
            stop = int(np.searchsorted(sorted_rows, boundary, side='left'))
            end = int(sorted_rows[stop - 1]) + 1
            left, right = int(ptr[start]), int(ptr[end])
            values, indices = x['data'][left:right], x['indices'][left:right]
            if (not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values)
                    or not np.isfinite(values).all() or np.any(values < 0)
                    or not np.issubdtype(indices.dtype, np.integer)
                    or np.any(indices < 0) or np.any(indices >= shape[1])):
                raise ValueError('Invalid CSR count values or column indices')
            block = sparse.csr_matrix((values, indices, ptr[start:end + 1] - left),
                                      shape=(end - start, shape[1]))
            block = block[sorted_rows[position:stop] - start]
            if columns is not None:
                block = block[:, columns]
            blocks.append(block)
            position = stop
        combined = sparse.vstack(blocks, format='csr')
        return combined[np.argsort(order)].tocsr()
