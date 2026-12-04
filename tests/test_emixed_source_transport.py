import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
from emfm.models.author_emixed import verified_emixed_core,make_emixed_core_transport,author_emixed_rna

ROOT=Path(__file__).resolve().parents[1]


class EMixedTransportTests(unittest.TestCase):
    def settings(self):
        manifest=ROOT/'configs/emixed-source-v1.json';source=ROOT/'cache/emixed-audit';spec=json.loads(manifest.read_text())
        if not (source/spec['archive_filename']).exists():self.skipTest('Optional exact publisher resource missing')
        return source,manifest,spec

    def test_core_only_matches_original_bytes_and_native_R_without_claiming_full_publisher_recheck(self):
        source,manifest,spec=self.settings();full,full_record=verified_emixed_core(source,manifest,prefer_transport=False)
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            bundle=make_emixed_core_transport(source,manifest,directory);spec['source_bundle']=bundle
            path=Path(directory)/'manifest.json';path.write_text(json.dumps(spec))
            small,record=verified_emixed_core(directory,path)
            self.assertEqual(full,small);self.assertLess(bundle['size'],7000)
            self.assertTrue(full_record['publisher_full_archive_verified_this_load']);self.assertFalse(record['publisher_full_archive_verified_this_load'])
            self.assertEqual(record['publisher_archive_sha256'],full_record['archive_sha256'])
            self.assertEqual(bundle,make_emixed_core_transport(source,manifest,directory))
            r=shutil.which('Rscript')
            if r:
                phi=np.asarray([[.8,.1],[.1,.8],[.1,.1]]);x=np.asarray([[.3,.7],[.6,.4]])@phi.T*10000
                full_spec=copy.deepcopy(spec);full_spec.pop('source_bundle',None)
                full_config=Path(directory)/'full-manifest.json';full_config.write_text(json.dumps(full_spec))
                a=author_emixed_rna(x,phi,source,r,full_config)
                b=author_emixed_rna(x,phi,directory,r,path)
                self.assertTrue(a['source']['publisher_full_archive_verified_this_load'])
                self.assertFalse(b['source']['publisher_full_archive_verified_this_load'])
                np.testing.assert_array_equal(a['native_read_fractions'],b['native_read_fractions'])

    def test_corrupt_archive_core_extra_member_name_and_link_rejected_before_R(self):
        source,manifest,spec=self.settings()
        for fault in ('archive','core','extra','unsafe','link','provenance'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
                current=copy.deepcopy(spec);bundle=make_emixed_core_transport(source,manifest,directory);current['source_bundle']=bundle
                path=Path(directory)/bundle['filename']
                if fault=='archive':path.write_bytes(path.read_bytes()+b'bad')
                elif fault in ('core','extra'):
                    with zipfile.ZipFile(path) as z:payload=z.read('EM_algo.R')
                    with zipfile.ZipFile(path,'w') as z:
                        z.writestr('EM_algo.R',payload+b'\n' if fault=='core' else payload)
                        if fault=='extra':z.writestr('unexpected.R','stop("must not execute")')
                    bundle['size']=path.stat().st_size;bundle['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                elif fault=='unsafe':bundle['filename']='../untrusted.zip'
                elif fault=='provenance':bundle['derived_from_full_publisher_archive_sha256']='0'*64
                config=Path(directory)/'manifest.json';config.write_text(json.dumps(current))
                with patch('emfm.models.author_emixed.subprocess.run',side_effect=AssertionError('No R before integrity validation')):
                    if fault=='link':
                        with patch.object(Path,'is_symlink',return_value=True):
                            with self.assertRaises(ValueError):verified_emixed_core(directory,config)
                    else:
                        with self.assertRaises(ValueError):verified_emixed_core(directory,config)
