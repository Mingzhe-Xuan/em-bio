import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from emfm.models.author_emixed import author_emixed_rna,verified_emixed_core
from emfm.models.count_mixture import fit_count_mixture

ROOT=Path(__file__).resolve().parents[1]


class AuthorEMixedTests(unittest.TestCase):
    def settings(self):
        spec=ROOT/'configs/emixed-source-v1.json';record=json.loads(spec.read_text())
        archive=ROOT/'cache/emixed-audit'
        if not (archive/record['archive_filename']).exists():self.skipTest('Optional exact author source resource not downloaded')
        r=shutil.which('Rscript')
        if not r:self.skipTest('Optional native R runtime absent')
        return archive,r,spec

    def fixture(self):
        rng=np.random.default_rng(82);phi=rng.uniform(.1,1,(17,3));phi/=phi.sum(axis=0)
        theta=np.asarray([[.1,.2,.7],[.6,.2,.2]]);sizes=np.asarray([1.,3.,7.])
        q=theta*sizes;q/=q.sum(axis=1,keepdims=True)
        return phi,theta,sizes,q,100000*q@phi.T

    def test_unchanged_native_R_matches_independent_count_MLE_and_paper_size_correction(self):
        archive,r,spec=self.settings();phi,theta,sizes,q,x=self.fixture()
        actual=author_emixed_rna(x,phi,archive,r,spec,iterations=20000,stopping=1e-14,cell_sizes=sizes)
        np.testing.assert_allclose(actual['native_read_fractions'],q,atol=1e-10,rtol=0)
        np.testing.assert_allclose(actual['paper_cell_size_corrected_fractions'],theta,atol=1e-10,rtol=0)
        for i in range(len(x)):
            independent=fit_count_mixture(x[i],phi,solver='squarem',max_iter=4000,tol=1e-12)
            np.testing.assert_allclose(actual['native_read_fractions'][i],independent['weights'],atol=1e-9,rtol=0)
        self.assertTrue(actual['source']['core_executed_without_edits']);self.assertIn('R_VERSION',actual['r_stdout'])

    def test_released_cell_size_argument_and_neutral_DNA_do_not_change_RNA_output(self):
        archive,r,spec=self.settings();phi,theta,sizes,q,x=self.fixture()
        a=author_emixed_rna(x,phi,archive,r,spec,cell_sizes=sizes)
        b=author_emixed_rna(x,phi,archive,r,spec,cell_sizes=[9,2,1])
        c=author_emixed_rna(x,phi,archive,r,spec,cell_sizes=sizes,neutral_dna_beta=.2)
        np.testing.assert_array_equal(a['native_read_fractions'],b['native_read_fractions'])
        np.testing.assert_array_equal(a['native_read_fractions'],c['native_read_fractions'])
        self.assertGreater(np.max(np.abs(a['paper_cell_size_corrected_fractions']-b['paper_cell_size_corrected_fractions'])),.1)

    def test_source_corruption_rejected_before_R_and_invalid_input_rejected(self):
        archive,r,spec=self.settings();phi,theta,sizes,q,x=self.fixture()
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            changed=json.loads(spec.read_text());changed['files'][2]['sha256']='0'*64
            bad=Path(directory)/'manifest.json';bad.write_text(json.dumps(changed))
            with patch('emfm.models.author_emixed.subprocess.run',side_effect=AssertionError('No R before integrity validation')):
                with self.assertRaisesRegex(ValueError,'original EMixed R source'):author_emixed_rna(x,phi,archive,r,bad)
        for invalid in (np.zeros_like(x),-x):
            with self.assertRaises(ValueError):author_emixed_rna(invalid,phi,archive,r,spec)
        with self.assertRaises(ValueError):author_emixed_rna(x,phi*2,archive,r,spec)
        with self.assertRaises(ValueError):author_emixed_rna(x,phi,archive,r,spec,cell_sizes=[1,0,2])
