import gzip
from pathlib import Path
import tempfile
import unittest

from emfm.data.sciplex3 import (read_original_rows, read_hash_map, read_drug_map,
                               recover_original_identity, harmonized_conflicts)


class SciPlex3MetadataTests(unittest.TestCase):
    def fixture(self, *, vehicle=False, time=24):
        source = dict(well_oligo='plate6_A9', plate_oligo='plate44', cell_type='MCF7',
                      replicate='rep2', time_point=str(time), drug_dose='S0001_1' if vehicle else 'S2718_1')
        row = {**source, 'cell': 'cell1', 'top_oligo_W': 'plate6_A9', 'top_oligo_P': 'plate44',
               'culture_plate': 'plate44', 'catalog_number': 'S0000' if vehicle else 'S2718',
               'treatment': 'S0000' if vehicle else 'S2718', 'vehicle': 'TRUE' if vehicle else 'FALSE',
               'dose': '0' if vehicle else '10000', 'product_name': 'Vehicle' if vehicle else 'TAK-901',
               'hash_umis_W': '5', 'hash_umis_P': '5', 'top_to_second_best_ratio_W': '5',
               'top_to_second_best_ratio_P': '5', 'rt_well': '100'}
        return row, {('plate6_A9', 'plate44'): source}, {'S2718': 'TAK-901'}

    def test_implicit_r_row_names_and_quoted_fields_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pdata.gz'
            with gzip.open(path, 'wt') as f:
                f.write('"cell" "product_name"\n"cell1" "cell1" "Drug with spaces"\n')
            self.assertEqual(list(read_original_rows(path)), [{'cell': 'cell1', 'product_name': 'Drug with spaces'}])
            for body in ['"cell2" "cell1" "Drug"', '"cell1" "cell1" "Drug" "extra"']:
                with gzip.open(path, 'wt') as f:
                    f.write('"cell" "product_name"\n' + body + '\n')
                with self.assertRaises(ValueError):
                    list(read_original_rows(path))

    def test_reference_maps_require_unambiguous_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'hash.tsv'
            line = 'W\tP\tA549\trep1\t24\tS2718_1\n'
            path.write_text(line)
            self.assertEqual(read_hash_map(path)[('W', 'P')]['cell_type'], 'A549')
            path.write_text(line * 2)
            with self.assertRaises(ValueError):
                read_hash_map(path)
            path = Path(directory) / 'drug.tsv'
            path.write_text('"Catalog.Number"\t"Product.Name"\n"S2718"\t"TAK-901"\n')
            self.assertEqual(read_drug_map(path), {'S2718': 'TAK-901'})

    def test_hash_threshold_is_inclusive_and_positive_infinite_ratio_is_valid(self):
        row, mapping, drugs = self.fixture()
        row['top_to_second_best_ratio_W'] = 'Inf'
        result = recover_original_identity(row, mapping, drugs)
        self.assertTrue(result['identity_verified'])
        self.assertTrue(result['eligible_24h'])
        self.assertTrue(result['physical_dose_unit_verified'])
        self.assertEqual(result['dose_unit'], 'nM')
        self.assertEqual(result['dose_encoded'], 10000)

    def test_unknown_labels_never_become_controls(self):
        row, mapping, drugs = self.fixture()
        row['top_oligo_P'] = 'NA'
        result = recover_original_identity(row, mapping, drugs)
        self.assertFalse(result['identity_verified'])
        self.assertFalse(result['hash_qc_pass'])
        self.assertFalse(result['eligible_24h'])
        self.assertNotIn('drug', result)

    def test_original_identity_conflicts_are_rejected(self):
        for field, value in [('cell_type', 'A549'), ('replicate', 'rep1'), ('time_point', '72'),
                             ('catalog_number', 'S9999'), ('dose', '1000'), ('vehicle', 'TRUE'),
                             ('product_name', 'Other drug'), ('well_oligo', 'other')]:
            with self.subTest(field=field):
                row, mapping, drugs = self.fixture()
                row[field] = value
                result = recover_original_identity(row, mapping, drugs)
                self.assertFalse(result['identity_verified'])
                self.assertFalse(result['eligible_24h'])

    def test_hash_quality_missing_low_and_rt_well_are_excluded(self):
        for field, value in [('hash_umis_W', '4'), ('hash_umis_P', '5.5'),
                             ('top_to_second_best_ratio_P', '4.999'),
                             ('top_to_second_best_ratio_W', 'NA'), ('rt_well', '1')]:
            with self.subTest(field=field):
                row, mapping, drugs = self.fixture()
                row[field] = value
                result = recover_original_identity(row, mapping, drugs)
                self.assertTrue(result['identity_verified'])
                self.assertFalse(result['hash_qc_pass'])
                self.assertFalse(result['eligible_24h'])

    def test_author_vehicle_and_time_are_explicit(self):
        for time in (24, 72):
            row, mapping, drugs = self.fixture(vehicle=True, time=time)
            result = recover_original_identity(row, mapping, drugs)
            self.assertTrue(result['identity_verified'])
            self.assertEqual(result['drug'], 'control')
            self.assertEqual(result['dose_encoded'], 0)
            self.assertEqual(result['eligible_24h'], time == 24)

    def test_harmonized_values_must_match_original_even_when_missing(self):
        row, mapping, drugs = self.fixture()
        identity = recover_original_identity(row, mapping, drugs)
        labels = dict(perturbation='TAK-901', dose_value='10000', time='24.0', cell_line='MCF7',
                      replicate='rep2', well='plate6_A9', plate='plate44')
        self.assertEqual(harmonized_conflicts(identity, labels), [])
        labels.update(perturbation='control', dose_value=None)
        self.assertEqual(harmonized_conflicts(identity, labels), ['perturbation', 'dose_value'])
