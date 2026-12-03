from contextlib import contextmanager, redirect_stdout
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from scipy import sparse

from emfm.data.external_cohort import load_prepared_cohort


class ExternalCohortEntryTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / 'scripts/prepare_sciplex3_cohort.py'
        spec = importlib.util.spec_from_file_location('external_cohort_entry_fixture', source)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    @contextmanager
    def fixture(self, *, bad_exit=False, wrong_cell=False):
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                Path('logs').mkdir()
                matrix_path = Path('data/external-validation/sciplex3_13350497/SrivatsanTrapnell2020_sciplex3.h5ad')
                matrix_path.parent.mkdir(parents=True)
                matrix = sparse.csr_matrix([[1, 4, 8], [0, 3, 0], [0, 0, 7], [4, 4, 0]], dtype=np.int32)
                with h5py.File(matrix_path, 'w') as f:
                    x = f.create_group('X'); x.attrs['shape'] = matrix.shape; x.attrs['encoding-type'] = 'csr_matrix'
                    for name in ['data', 'indices', 'indptr']:
                        x.create_dataset(name, data=getattr(matrix, name))
                    obs = f.create_group('obs'); obs.attrs['_index'] = '_index'
                    obs.create_dataset('_index', data=np.asarray(['cell0', 'cell1', 'cell2', 'cell3'], dtype='S'))
                    var = f.create_group('var'); var.attrs['_index'] = 'gene_symbol'
                    var.create_dataset('gene_symbol', data=np.asarray(['MT-ND1', 'A', 'MouseGene'], dtype='S'))
                    var.create_dataset('ensembl_id', data=np.asarray(['ENSG1', 'ENSG2', 'ENSMUSG1'], dtype='S'))
                folder = Path('runs/metadata-fixture'); folder.mkdir(parents=True)
                records = []
                for index in [2, 1, 0, 3]:
                    control = index == 0
                    records.append(dict(h5ad_row=index, cell_id='wrong' if wrong_cell and index == 1 else f'cell{index}',
                        catalog_number='S0000' if control else 'S1030', drug='control' if control else 'Drug',
                        vehicle=control, dose_encoded=0 if control else 100, cell_line='MCF7' if index == 3 else 'A549',
                        time=24, replicate='rep1', culture_unit=f'well{index}', identity_verified=True,
                        hash_qc_pass=True, eligible_24h=True, dose_unit='nM', physical_dose_unit_verified=True))
                with gzip.open(folder/'cohort_24h.jsonl.gz', 'wt') as f:
                    for record in records:f.write(json.dumps(record)+'\n')
                sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
                (folder/'completed.json').write_text(json.dumps(dict(commit='a'*40, job_id='fixture-metadata',
                    cohort_observed_sha256=sha(folder/'cohort_24h.jsonl.gz'), matrix_observed_sha256=sha(matrix_path))))
                Path('logs/job-fixture-metadata-status.json').write_text(json.dumps(dict(source_commit='a'*40, exit_code=1 if bad_exit else 0)))
                Path('configuration.json').write_text(json.dumps(dict(catalog_numbers=['S1030'], cell_lines=['A549'],
                    time_hours=24, measured_doses_nm=[0, 100], pilot_qc_sensitivity=dict(min_human_umis=3,
                    min_human_genes=1, max_percent_mito=20))))
                with patch.dict(os.environ, {'SLURM_JOB_ID':'fixture-cohort', 'EMFM_JOB_SOURCE_COMMIT':'b'*40}):
                    with patch('sys.argv', ['prepare', '--metadata-dir',str(folder), '--configuration','configuration.json', '--run-id','fixture']), redirect_stdout(io.StringIO()):
                        yield Path('runs/validation-cohorts/fixture')
            finally:
                os.chdir(original)

    def test_complete_entry_preserves_global_cell_rows_filters_human_and_records_exclusions(self):
        with self.fixture() as output:
            self.module.main()
            counts = sparse.load_npz(output/'counts.npz')
            np.testing.assert_array_equal(counts.toarray(), [[1, 4], [0, 3]])
            with np.load(output/'genes.npz', allow_pickle=False) as genes:
                np.testing.assert_array_equal(genes['original_var_indices'], [0, 1])
                np.testing.assert_array_equal(genes['symbols'], ['MT-ND1', 'A'])
            with gzip.open(output/'cohort.jsonl.gz', 'rt') as f: records=[json.loads(x) for x in f]
            self.assertEqual([(r['cohort_row'], r['h5ad_row'], r['cell_id']) for r in records], [(0,0,'cell0'),(1,1,'cell1')])
            audit=json.loads((output/'audit.json').read_text())
            self.assertEqual(audit['zero_human_library_excluded'],1)
            self.assertEqual(audit['panel_exclusion_counts'],{'outside_panel':1})
            complete=json.loads((output/'completed.json').read_text())
            self.assertEqual(complete['commit'],'b'*40)
            for name, artifact in complete['artifacts'].items():
                self.assertEqual(hashlib.sha256((output/name).read_bytes()).hexdigest(),artifact['sha256'])

    def test_failed_metadata_exit_blocks_count_extraction(self):
        with self.fixture(bad_exit=True):
            with patch('emfm.data.h5ad_rows.read_csr_rows',side_effect=AssertionError('Counts must stay closed')):
                with self.assertRaisesRegex(ValueError,'independent successful'):
                    self.module.main()

    def test_mismatched_cell_id_blocks_count_extraction(self):
        with self.fixture(wrong_cell=True):
            with patch('emfm.data.h5ad_rows.read_csr_rows',side_effect=AssertionError('Counts must stay closed')):
                with self.assertRaisesRegex(ValueError,'cell ID'):
                    self.module.main()

    def completed_fixture(self, output):
        self.module.main()
        Path('logs/job-fixture-cohort-status.json').write_text(json.dumps(
            dict(source_commit='b'*40, exit_code=0)))

    def test_prepared_loader_checks_all_artifacts_and_preserves_axes(self):
        with self.fixture() as output:
            self.completed_fixture(output)
            counts, genes, records, _, _ = load_prepared_cohort(output)
            np.testing.assert_array_equal(counts.toarray(), [[1, 4], [0, 3]])
            self.assertEqual([r['h5ad_row'] for r in records], [0, 1])
            self.assertEqual(genes['symbols'].tolist(), ['MT-ND1', 'A'])
            with (output/'counts.npz').open('ab') as f:f.write(b'corrupt')
            with self.assertRaisesRegex(ValueError,'integrity'):
                load_prepared_cohort(output)

    def test_prepared_loader_refuses_changed_config_or_failed_exit(self):
        with self.fixture() as output:
            self.completed_fixture(output)
            Path('logs/job-fixture-cohort-status.json').write_text(json.dumps(dict(source_commit='b'*40,exit_code=1)))
            with self.assertRaisesRegex(ValueError,'independent successful'):
                load_prepared_cohort(output)
            Path('logs/job-fixture-cohort-status.json').write_text(json.dumps(dict(source_commit='b'*40,exit_code=0)))
            with (output/'config.json').open('a') as f:f.write(' ')
            with self.assertRaisesRegex(ValueError,'schema/config'):
                load_prepared_cohort(output)
