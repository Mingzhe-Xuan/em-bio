import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

from emfm.data.h5ad_audit import audit_h5ad


class H5ADAuditTests(unittest.TestCase):
    def make(self, path, kind='csr_matrix', legacy=False):
        array = np.array([[1., 0., 2.], [0., 3., 0.], [2., 0., 0.], [0., 0., 0.]])
        matrix = sparse.csr_matrix(array) if kind == 'csr_matrix' else sparse.csc_matrix(array)
        with h5py.File(path, 'w') as handle:
            x = handle.create_group('X')
            x.attrs['encoding-type'], x.attrs['shape'] = kind, matrix.shape
            for name in ('data', 'indices', 'indptr'):
                x.create_dataset(name, data=getattr(matrix, name))
            for table, ids in [('obs', ['c0', 'c1', 'c2', 'c3']), ('var', ['A', 'B', 'C'])]:
                group = handle.create_group(table)
                group.attrs['_index'] = '_index'
                group.create_dataset('_index', data=np.array(ids, dtype='S'))
            obs = handle['obs']
            obs.attrs['column-order'] = np.array(['perturbation', 'dose_value', 'cell_type', 'quality'], dtype='S')
            if legacy:
                obs.create_dataset('perturbation', data=[0, 0, 1, -1])
                categories = obs.create_group('__categories')
                categories.create_dataset('perturbation', data=np.array(['control', 'Dex'], dtype='S'))
            else:
                label = obs.create_group('perturbation')
                label.create_dataset('codes', data=[0, 0, 1, -1])
                label.create_dataset('categories', data=np.array(['control', 'Dex'], dtype='S'))
            obs.create_dataset('dose_value', data=[0., 0., 1., np.nan])
            obs.create_dataset('cell_type', data=np.array(['A549'] * 4, dtype='S'))
            quality = obs.create_group('quality')
            quality.create_dataset('values', data=[1., 2., 3., 4.])
            quality.create_dataset('mask', data=[False, True, False, False])
        return array

    def test_csr_and_csc_match_exact_counts_and_empty_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            results = []
            for kind in ('csr_matrix', 'csc_matrix'):
                path = Path(directory) / (kind + '.h5ad')
                self.make(path, kind)
                result = audit_h5ad(path, chunk_entries=2)
                self.assertEqual(result['shape'], [4, 3])
                self.assertEqual(result['stored_entries'], 4)
                self.assertTrue(result['nonnegative_integer_values'])
                self.assertFalse(result['raw_count_provenance_verified'])
                self.assertEqual(result['zero_library_cells'], 1)
                self.assertEqual(result['library_size_summary']['quantiles_0_1_50_99_100'][2], 2.5)
                results.append(result)
            self.assertEqual(results[0]['library_size_summary'], results[1]['library_size_summary'])
            self.assertEqual(results[0]['stored_entries_per_cell_summary'], results[1]['stored_entries_per_cell_summary'])

    def test_modern_legacy_and_nullable_labels_never_promote_missing_to_control(self):
        with tempfile.TemporaryDirectory() as directory:
            for legacy in (False, True):
                path = Path(directory) / ('legacy.h5ad' if legacy else 'modern.h5ad')
                self.make(path, legacy=legacy)
                result = audit_h5ad(path)
                labels = result['tables']['obs']['columns']['perturbation']
                self.assertEqual(labels['missing_or_nonfinite'], 1)
                self.assertEqual(result['tables']['obs']['columns']['quality']['missing_or_nonfinite'], 1)
                self.assertEqual(sum(x['cells'] for x in result['candidate_joint_counts'] if x['perturbation'] == '<missing>'), 1)
                self.assertEqual(sum(x['cells'] for x in result['candidate_joint_counts'] if x['perturbation'] == 'control'), 2)

    def test_non_raw_values_are_flagged_instead_of_certified_as_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'nonraw.h5ad'
            self.make(path)
            with h5py.File(path, 'r+') as handle:
                handle['X/data'][:] = [np.nan, -.5, 3.5, 2.]
            result = audit_h5ad(path)
            self.assertFalse(result['nonnegative_integer_values'])
            self.assertEqual((result['nonfinite_values'], result['negative_values'], result['fractional_values']), (1, 1, 2))

    def test_invalid_identifiers_pointers_indices_and_codes_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            cases = [('_index', 'obs/_index', 3, b'c0'), ('pointers', 'X/indptr', 0, 1),
                     ('indices', 'X/indices', 0, 3), ('codes', 'obs/perturbation/codes', 0, -2)]
            for name, key, index, value in cases:
                with self.subTest(name=name):
                    path = Path(directory) / (name + '.h5ad')
                    self.make(path)
                    with h5py.File(path, 'r+') as handle:
                        handle[key][index] = value
                    with self.assertRaises(ValueError):
                        audit_h5ad(path)

    def test_joint_output_limit_retains_complete_population_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'truncated.h5ad'
            self.make(path)
            result = audit_h5ad(path, max_joint_labels=1)
            self.assertTrue(result['joint_rows_truncated'])
            self.assertEqual(len(result['candidate_joint_counts']), 1)
            self.assertEqual(result['joint_cells_including_missing'], 4)

    def test_sparse_shape_cannot_silently_truncate_fractional_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'shape.h5ad'
            self.make(path)
            with h5py.File(path, 'r+') as handle:
                handle['X'].attrs['shape'] = [4.5, 3.]
            with self.assertRaisesRegex(ValueError, 'integer dimensions'):
                audit_h5ad(path)
