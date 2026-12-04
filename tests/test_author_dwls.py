import json
import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile
import numpy as np
from emfm.models.author_dwls import load_author_dwls,pure_cpm_signatures

ROOT=Path(__file__).resolve().parents[1]


class AuthorDWLSTests(unittest.TestCase):
    def test_unmodified_publisher_functions_recover_tiny_known_mixture_and_verify_source(self):
        path=ROOT/'configs/deconversation-dwls-source-v1.json'
        spec=json.loads(path.read_text())
        if not (ROOT/'cache/deconvolution-audit'/spec['archive_filename']).is_file():
            self.skipTest('Optional pinned publisher source archive has not been downloaded')
        solver,record=load_author_dwls(ROOT/'cache/deconvolution-audit',path)
        self.assertTrue(record['functions_extracted_without_edits']);self.assertEqual(len(record['function_ast_sha256']),4)
        rng=np.random.default_rng(8);signature=rng.uniform(1,10,(42,3));signature=signature/signature.sum(axis=0)*1e6
        expected=np.asarray([.1,.3,.6]);observed=signature@expected
        actual=solver(signature,observed);np.testing.assert_allclose(actual,expected,atol=1e-10)
        np.testing.assert_array_equal(actual,solver(signature,observed))
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            spec=json.loads(path.read_text());spec['source_sha256']='0'*64;bad=Path(directory)/'manifest.json';bad.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):load_author_dwls(ROOT/'cache/deconvolution-audit',bad)
            spec=json.loads(path.read_text());other=Path(directory)/spec['archive_filename']
            with zipfile.ZipFile(ROOT/'cache/deconvolution-audit'/spec['archive_filename']) as source,zipfile.ZipFile(other,'w') as target:
                target.writestr(spec['member'],source.read(spec['member']));target.writestr('unexpected.py','raise RuntimeError()')
            spec['archive_size']=other.stat().st_size;spec['archive_sha256']=hashlib.sha256(other.read_bytes()).hexdigest();bad.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'Exact unique'):load_author_dwls(directory,bad)
            spec['source_sha256']=record['source_sha256'];spec['archive_sha256']='0'*64;bad.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):load_author_dwls(ROOT/'cache/deconvolution-audit',bad)

    def test_signatures_are_training_only_and_cpm_scale_is_explicit(self):
        x=np.asarray([[10,2,1],[100,20,10],[1,20,2],[1,2,30],[900,800,700]],dtype=float)
        pure=np.asarray([0,0,1,2,-1]);reference=np.arange(4)
        before=pure_cpm_signatures(x,reference,pure,3,.5);changed=x.copy();changed[-1]=1
        after=pure_cpm_signatures(changed,reference,pure,3,.5)
        for key in before:
            np.testing.assert_array_equal(before[key],after[key]);np.testing.assert_allclose(before[key].sum(axis=0),1e6)
        np.testing.assert_allclose(before['mean-library-cpm'][:,0],np.asarray([10,2,1])/13*1e6)
        with self.assertRaises(ValueError):pure_cpm_signatures(x,np.arange(5),pure,3,.5)
        invalid=pure.copy();invalid[0]=3
        with self.assertRaises(ValueError):pure_cpm_signatures(x,reference,invalid,3,.5)
