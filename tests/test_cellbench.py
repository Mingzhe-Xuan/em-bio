import csv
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

import numpy as np

from emfm.data.cellbench import read_cellbench_pair


class CellbenchTests(unittest.TestCase):
    def fixture(self, root, *, wrong_id=False, duplicate_gene=False, value=3, invalid_fraction=False):
        counts=Path(root)/'counts.csv.gz';metadata=Path(root)/'metadata.csv.gz'
        with gzip.open(counts,'wt',newline='') as f:
            w=csv.writer(f);w.writerow(['','a','b','c','d'])
            w.writerows([['ENSG1',value,0,1,2],['ERCC-00002',1,1,1,1],
                         ['ERCC1',2,3,0,2],['ENSG1' if duplicate_gene else 'ENSG2',0,2,2,0]])
        with gzip.open(metadata,'wt',newline='') as f:
            w=csv.writer(f);w.writerow(['','H1975_prop','H2228_prop','HCC827_prop','RNA_amount'])
            w.writerows([['d',.5,.25,.25,'15'],['c',0,0,1,'30'],['b',0,1,0,'30'],
                         ['wrong' if wrong_id else 'a','NA' if invalid_fraction else 1,0,0,'30']])
        return counts,metadata

    def test_metadata_reordered_by_exact_ids_and_counts_transposed_without_loss(self):
        with tempfile.TemporaryDirectory() as root:
            values=read_cellbench_pair(*self.fixture(root))
        counts,genes,ercc,fractions,valid,records,audit=values
        np.testing.assert_array_equal(counts.toarray(),np.array([[3,0,1,2],[1,1,1,1],[2,3,0,2],[0,2,2,0]]).T)
        self.assertEqual([r['cell_id'] for r in records],['a','b','c','d'])
        np.testing.assert_array_equal(fractions[0],[1,0,0]);self.assertTrue(valid.all())
        self.assertEqual(audit['pure_reference_samples_by_component'],{'H1975':1,'H2228':1,'HCC827':1})
        np.testing.assert_array_equal(ercc,[False,True,False,False])
        self.assertTrue(audit['count_and_fraction_contract_satisfied'])
        self.assertFalse(audit['rna_mass_calibration_verified'])

    def test_unknown_fraction_is_retained_as_invalid_not_imputed(self):
        with tempfile.TemporaryDirectory() as root:
            _,_,_,fractions,valid,records,audit=read_cellbench_pair(*self.fixture(root,invalid_fraction=True))
        self.assertTrue(np.isnan(fractions[0,0]));self.assertFalse(valid[0])
        self.assertEqual(records[0]['source_metadata']['H1975_prop'],'NA')
        self.assertFalse(audit['count_and_fraction_contract_satisfied'])

    def test_R_omitted_index_header_preserves_first_sample_gene_and_annotation(self):
        with tempfile.TemporaryDirectory() as root:
            paths=self.fixture(root);expected=read_cellbench_pair(*paths)
            for path in paths:
                with gzip.open(path,'rt',newline='') as handle:rows=list(csv.reader(handle))
                rows[0]=rows[0][1:]
                with gzip.open(path,'wt',newline='') as handle:csv.writer(handle).writerows(rows)
            actual=read_cellbench_pair(*paths)
        np.testing.assert_array_equal(actual[0].toarray(),expected[0].toarray())
        for index in range(1,5):np.testing.assert_array_equal(actual[index],expected[index])
        self.assertEqual(actual[5],expected[5])
        self.assertEqual(actual[6]['csv_index_formats'],{'counts':'R omitted row-name header','metadata':'R omitted row-name header'})

    def test_irregular_csv_widths_are_not_guessed_or_skipped(self):
        for which in (0,1):
            with self.subTest(which=which),tempfile.TemporaryDirectory() as root:
                paths=self.fixture(root)
                with gzip.open(paths[which],'rt',newline='') as handle:rows=list(csv.reader(handle))
                rows[1]=rows[1]+['extra','extra']
                with gzip.open(paths[which],'wt',newline='') as handle:csv.writer(handle).writerows(rows)
                with self.assertRaisesRegex(ValueError,'first-row width'):read_cellbench_pair(*paths)

    def test_duplicate_or_mismatched_identity_and_invalid_count_representations_refused(self):
        for changes in [dict(wrong_id=True),dict(duplicate_gene=True),dict(value=-1),dict(value=.5),dict(value=np.nan)]:
            with self.subTest(changes=changes),tempfile.TemporaryDirectory() as root:
                with self.assertRaises(ValueError):read_cellbench_pair(*self.fixture(root,**changes))


class CellbenchEntryTests(unittest.TestCase):
    @contextmanager
    def fixture(self, bad_exit=False):
        source=Path(__file__).resolve().parents[1]/'scripts/audit_cellbench_csv.py'
        spec=importlib.util.spec_from_file_location('cellbench_entry_fixture',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        prior=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                base=Path('data/cellbench/sources');base.mkdir(parents=True);Path('logs').mkdir()
                count,metadata=CellbenchTests().fixture(Path(directory))
                assets=[]
                for tech in ['celseq2','sortseq']:
                    for kind,original in [('count',count),('metadata',metadata)]:
                        path=base/f'RNAmix_{tech}.{kind}.csv.gz';b=original.read_bytes();path.write_bytes(b)
                        assets.append(dict(filename=path.name,size=len(b),observed_reference_sha256=hashlib.sha256(b).hexdigest(),
                            publisher_git_blob_sha1=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()))
                manifest=Path('manifest.json');manifest.write_text(json.dumps(dict(author_git_commit='fixed-author',assets=assets)))
                Path('source.json').write_text(json.dumps(dict(job_id='source',commit='a'*40,output=str(base),
                    manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())))
                Path('logs/job-source-status.json').write_text(json.dumps(dict(exit_code=1 if bad_exit else 0,source_commit='a'*40)))
                with patch.dict(os.environ,{'SLURM_JOB_ID':'audit','EMFM_JOB_SOURCE_COMMIT':'b'*40}), \
                        patch('sys.argv',['audit','--sources-record','source.json','--manifest',str(manifest),'--run-id','fixture']),redirect_stdout(io.StringIO()):
                    yield module,Path('runs/deconvolution-data/fixture')
            finally:
                os.chdir(prior)

    def test_complete_entry_keeps_source_contract_and_hashes_all_cached_artifacts(self):
        with self.fixture() as (module,output):
            module.main();done=json.loads((output/'completed.json').read_text())
            self.assertEqual(done['commit'],'b'*40)
            self.assertEqual(set(done['datasets']),{'celseq2','sortseq'})
            self.assertEqual(done['datasets']['celseq2']['standard_ercc_gene_ids'],1)
            self.assertFalse(done['datasets']['celseq2']['rna_mass_calibration_verified'])
            for name,artifact in done['artifacts'].items():
                self.assertEqual(hashlib.sha256((output/name).read_bytes()).hexdigest(),artifact['sha256'])

    def test_failed_source_exit_blocks_count_opening(self):
        with self.fixture(bad_exit=True) as (module,_):
            with patch('emfm.data.cellbench.read_cellbench_pair',side_effect=AssertionError('must stay closed')):
                with self.assertRaisesRegex(ValueError,'Independent successful'):module.main()
