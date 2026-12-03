import unittest

import numpy as np
from scipy import sparse

from emfm.data.external_cohort import select_panel_records, human_rna_quality


class ExternalCohortTests(unittest.TestCase):
    def row(self, index, catalog='S1030', **changes):
        control = catalog == 'S0000'
        return {'h5ad_row': index, 'cell_id': f'cell{index}', 'catalog_number': catalog,
                'drug': 'control' if control else 'Drug', 'vehicle': control,
                'dose_encoded': 0 if control else 100, 'cell_line': 'A549', 'time': 24,
                'replicate': 'rep1', 'culture_unit': f'well{index}', 'identity_verified': True,
                'hash_qc_pass': True, 'eligible_24h': True, 'dose_unit': 'nM',
                'physical_dose_unit_verified': True, **changes}

    def test_selection_preserves_source_order_and_never_promotes_missing_to_control(self):
        records = [self.row(5), self.row(2, 'S0000'), self.row(3, time=72),
                   self.row(4, identity_verified=False), self.row(6, dose_unit=None),
                   self.row(7, cell_line='K562')]
        selected, reasons = select_panel_records(records, ['S1030'], ['A549'])
        self.assertEqual([r['h5ad_row'] for r in selected], [2, 5])
        self.assertEqual(reasons, dict(not_24h=1, unverified_identity_or_hash=1,
                                      unverified_units=1, outside_panel=1))

    def test_conflicting_vehicle_duplicate_identity_and_bad_rows_refused(self):
        for bad in [self.row(1, vehicle=True), self.row(1, dose_encoded=0),
                    self.row(1, 'S0000', drug='Unknown'), self.row(1, h5ad_row=1.5),
                    self.row(1, culture_unit=None)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                select_panel_records([bad], ['S1030'], ['A549'])
        for duplicate in [self.row(1, cell_id='other'), self.row(2, cell_id='cell1')]:
            with self.assertRaises(ValueError):
                select_panel_records([self.row(1), duplicate], ['S1030'], ['A549'])

    def test_rna_primary_keeps_injured_cells_and_sensitivity_threshold_is_inclusive(self):
        counts = sparse.csr_matrix([[100, 399, 1], [101, 398, 1], [0, 0, 0]])
        quality = human_rna_quality(counts, ['MT-ND1', 'A', 'B'], min_human_genes=3)
        np.testing.assert_array_equal(quality['human_umis'], [500, 500, 0])
        np.testing.assert_array_equal(quality['primary_rna_pass'], [True, True, False])
        np.testing.assert_array_equal(quality['pilot_qc_sensitivity_pass'], [True, False, False])
        self.assertTrue(np.isnan(quality['human_percent_mito'][2]))

    def test_sparse_duplicates_do_not_inflate_detected_genes_or_modify_input(self):
        counts = sparse.csr_matrix((np.array([40., 60., 400.]), np.array([0, 0, 1]), np.array([0, 3])), shape=(1, 2))
        quality = human_rna_quality(counts, ['MT-ND1', 'A'], min_human_genes=2)
        self.assertEqual(quality['human_genes'][0], 2)
        self.assertTrue(quality['pilot_qc_sensitivity_pass'][0])
        self.assertEqual(counts.nnz, 3)

    def test_invalid_rna_counts_and_gene_identity_refused(self):
        for counts, symbols in [(np.array([[-1., 1]]), ['A', 'B']),
                                (np.array([[np.nan, 1]]), ['A', 'B']),
                                (np.array([[1., 1]]), ['A', 'A']),
                                (np.array([[1., 1]]), ['A'])]:
            with self.subTest(symbols=symbols), self.assertRaises(ValueError):
                human_rna_quality(counts, symbols)
