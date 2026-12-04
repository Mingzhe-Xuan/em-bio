import csv
from pathlib import Path
import tempfile
import unittest
from emfm.data.morandini_metadata import audit_morandini_metadata,FLOW


class MorandiniMetadataTests(unittest.TestCase):
    def fixture(self,path,rows):
        fields=['Subject','Age','Sex','GSM_rna','SRR_rna',*FLOW]
        with Path(path).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields,delimiter='\t');writer.writeheader()
            for row in rows:writer.writerow({'Age':'30','Sex':'F',**{name:'10' for name in FLOW},**row})

    def test_exact_accessions_preserve_donor_groups_and_original_flow_units(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'meta.tsv'
            self.fixture(path,[{'Subject':'d1','SRR_rna':'s1','GSM_rna':'g1'},
                               {'Subject':'d1','SRR_rna':'s2','GSM_rna':'g2','Age':'NA','CD8_T_Cells':'NA'}])
            actual=audit_morandini_metadata(path,['s2','s1'])
            self.assertTrue(actual['donor_grouping_verified']);self.assertEqual(actual['donor_ids'],['d1','d1'])
            self.assertEqual(actual['unique_donors'],1);self.assertEqual(actual['repeated_donor_ids'],['d1'])
            self.assertEqual(actual['age']['missing'],1);self.assertEqual(actual['gating_total_diagnostics']['T_children_sum']['missing'],1)
            self.assertEqual(actual['gating_total_diagnostics']['coarse_sum']['median'],30)
            self.assertFalse(actual['fraction_denominator_verified'])

    def test_no_prefix_guessing_and_conflicting_literal_mappings_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'meta.tsv'
            self.fixture(path,[{'Subject':'d1','SRR_rna':'s1','GSM_rna':'s2'},{'Subject':'d2','SRR_rna':'s2','GSM_rna':'s1'}])
            self.assertEqual(audit_morandini_metadata(path,['s1','s2'])['status'],'conflicting_donor_mappings')
            self.assertFalse(audit_morandini_metadata(path,['RNA_d1'])['donor_grouping_verified'])
            self.assertEqual(audit_morandini_metadata(path,['s1','s1'])['status'],'duplicate_expression_sample_ids')

    def test_equivalent_literal_columns_are_allowed_but_duplicate_accession_rows_are_not(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'meta.tsv'
            self.fixture(path,[{'Subject':'d1','SRR_rna':'s1','GSM_rna':'s1'},{'Subject':'d2','SRR_rna':'s2','GSM_rna':'s2'}])
            actual=audit_morandini_metadata(path,['s1','s2'])
            self.assertTrue(actual['donor_grouping_verified']);self.assertEqual(actual['matching_identifier_columns'],['GSM_rna','SRR_rna'])
            self.fixture(path,[{'Subject':'d1','SRR_rna':'s1','GSM_rna':'g1'},{'Subject':'d2','SRR_rna':'s1','GSM_rna':'g2'}])
            self.assertFalse(audit_morandini_metadata(path,['s1'])['donor_grouping_verified'])

    def test_missing_subject_identity_is_never_certified_as_a_donor(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'meta.tsv';self.fixture(path,[{'Subject':'NA','SRR_rna':'s1','GSM_rna':'g1'}])
            actual=audit_morandini_metadata(path,['s1'])
            self.assertFalse(actual['donor_grouping_verified']);self.assertEqual(actual['metadata_unique_subjects'],0)
            self.assertEqual(actual['metadata_missing_subjects'],1)
