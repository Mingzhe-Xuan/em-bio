import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from emfm.data.immune_program import load_kang_export

ROOT = Path(__file__).resolve().parents[1]


class ImmuneProgramInputTests(unittest.TestCase):
    def fixture(self, directory):
        # R CSC columns are cells; the Python CSR rows must retain this order.
        np.array([1., 2., 4.], dtype='<f8').tofile(directory/'counts-data-f64.bin')
        np.array([0, 2, 1], dtype='<i4').tofile(directory/'counts-indices-i32.bin')
        np.array([0, 2, 3], dtype='<i4').tofile(directory/'counts-indptr-i32.bin')
        pd.DataFrame({'key': ['genes', 'cells', 'sparse_class', 'r_version'], 'value': ['3', '2', 'dgCMatrix', 'tiny']}).to_csv(directory/'r-summary.tsv', sep='\t', index=False)
        pd.DataFrame({'cell_position': [0, 1], 'ind': ['donor1', 'donor2'], 'stim': ['ctrl', 'stim'], 'cell': ['T', 'B']}).to_csv(directory/'metadata.csv.gz', index=False, compression='gzip')
        pd.DataFrame({'gene_position': [0, 1, 2], 'ENSEMBL': ['ENSG1', 'ENSG2', 'ENSG3'], 'SYMBOL': ['A', 'B', 'C']}).to_csv(directory/'genes.csv.gz', index=False, compression='gzip')
        return {'expected_genes': 3, 'expected_cells': 2, 'required_metadata_fields': ['ind', 'stim', 'cell']}

    def test_R_CSC_export_is_exact_cells_by_genes_CSR_without_filtering(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            plan = self.fixture(directory)
            matrix, metadata, genes, audit = load_kang_export(directory, plan)
            np.testing.assert_array_equal(matrix.toarray(), [[1, 0, 2], [0, 4, 0]])
            self.assertEqual(audit['library_UMI_minimum'], 3)
            self.assertEqual(audit['library_UMI_maximum'], 4)
            self.assertFalse(audit['filters_applied'])
            self.assertEqual(metadata['ind'].tolist(), ['donor1', 'donor2'])

    def test_fractional_counts_or_wrong_sparse_axis_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            plan = self.fixture(directory)
            np.array([1.5, 2., 4.], dtype='<f8').tofile(directory/'counts-data-f64.bin')
            with self.assertRaises(ValueError):
                load_kang_export(directory, plan)
            self.fixture(directory)
            np.array([0, 3, 1], dtype='<i4').tofile(directory/'counts-indices-i32.bin')
            with self.assertRaises(ValueError):
                load_kang_export(directory, plan)

    def test_source_manifest_and_Slurm_guard(self):
        plan = json.loads((ROOT/'configs/deconvolution-program-source-v1.json').read_text())
        self.assertEqual(plan['asset']['size'], 39078983)
        self.assertEqual(len(plan['asset']['sha256']), 64)
        self.assertEqual(plan['range_retries'], 0)
        env = dict(os.environ)
        env.pop('SLURM_JOB_ID', None)
        env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        result = subprocess.run([sys.executable, str(ROOT/'scripts/deconvolution_program_inputs/acquire.py'),
                                 '--storage-root', 'not-created', '--run-id', 'unused', '--rscript', 'not-read', '--expected-source', 'unused'],
                                capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn('requires Slurm', result.stderr)


if __name__ == '__main__':
    unittest.main()
