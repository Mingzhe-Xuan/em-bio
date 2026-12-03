from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from scipy import sparse

from emfm.data.h5ad_rows import read_csr_rows


class H5ADRowTests(unittest.TestCase):
    def make(self, path, values=None):
        values = np.array([[1, 0, 2, 0], [0, 0, 0, 0], [0, 3, 0, 4],
                           [1, 2, 3, 4], [0, 0, 5, 0]], dtype=np.int32) if values is None else values
        matrix = sparse.csr_matrix(values)
        with h5py.File(path, 'w') as f:
            x = f.create_group('X')
            x.attrs['encoding-type'], x.attrs['shape'] = 'csr_matrix', matrix.shape
            for name in ['data', 'indices', 'indptr']:
                x.create_dataset(name, data=getattr(matrix, name))
        return values

    def test_noncontiguous_rows_columns_and_empty_cells_keep_requested_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tiny.h5ad'
            values = self.make(path)
            for budget in (1, 2, 100):
                for columns in (None, [3, 0, 2]):
                    with self.subTest(budget=budget, columns=columns):
                        rows = [4, 1, 0, 3]
                        actual = read_csr_rows(path, rows, columns=columns, chunk_entries=budget)
                        expected = values[rows] if columns is None else values[np.ix_(rows, columns)]
                        np.testing.assert_array_equal(actual.toarray(), expected)
                        self.assertEqual(actual.dtype, values.dtype)

    def test_float_duplicate_out_of_range_and_empty_indices_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tiny.h5ad'
            self.make(path)
            for rows in ([1.5], [1, 1], [-1], [5], [], [True]):
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    read_csr_rows(path, rows)
            for columns in ([1.5], [0, 0], [-1], [4], []):
                with self.subTest(columns=columns), self.assertRaises(ValueError):
                    read_csr_rows(path, [0], columns=columns)

    def test_scratch_read_spans_are_bounded_without_loading_all_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gaps.h5ad'
            values = np.ones((100, 20), dtype=np.int32)
            self.make(path, values)
            accesses = []
            original = h5py.Dataset.__getitem__
            def read(dataset, key):
                if dataset.name in ('/X/data', '/X/indices'):
                    self.assertIsInstance(key, slice)
                    accesses.append(key.stop - key.start)
                return original(dataset, key)
            with patch.object(h5py.Dataset, '__getitem__', read):
                result = read_csr_rows(path, [99, 1, 50], chunk_entries=45)
            np.testing.assert_array_equal(result.toarray(), values[[99, 1, 50]])
            self.assertTrue(accesses)
            self.assertLessEqual(max(accesses), 45)
            self.assertLess(sum(accesses), values.size)

    def test_broken_pointers_indices_counts_and_encoding_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'broken.h5ad'
            for name, dataset, index, value in [('ptr', 'indptr', 0, 1),
                    ('index', 'indices', 0, 4), ('count', 'data', 0, -1)]:
                with self.subTest(name=name):
                    self.make(path)
                    with h5py.File(path, 'r+') as f:
                        f['X/' + dataset][index] = value
                    with self.assertRaises(ValueError):
                        read_csr_rows(path, [0])
            self.make(path)
            with h5py.File(path, 'r+') as f:
                f['X'].attrs['encoding-type'] = 'csc_matrix'
            with self.assertRaises(ValueError):
                read_csr_rows(path, [0])
