import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from emfm.data.resource_parts import stage_verified_parts
import test_resource_parts as fixtures


class ResourceStagingTests(unittest.TestCase):
    def test_missing_and_incoming_parts_remain_missing_source_unchanged_and_reuse_is_exact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source';source.mkdir();asset,plan,_=fixtures.ResourcePartTests().fixture(source)
            p=source/'part-00001.bin';p.rename(Path(str(p)+'.sftp-partial'))
            before={p.name:p.read_bytes() for p in source.iterdir()};dest=root/'destination'
            result=stage_verified_parts(source,dest,asset)
            self.assertEqual(result['missing_indices'],[1]);self.assertFalse(result['full_model_adopted'])
            self.assertEqual(len(result['verified_parts']),len(plan['parts'])-1)
            self.assertFalse((dest/'part-00001.bin').exists())
            self.assertEqual(before,{p.name:p.read_bytes() for p in source.iterdir()})
            self.assertTrue(all(p['already_present'] for p in stage_verified_parts(source,dest,asset)['verified_parts']))

    def test_corrupt_source_manifest_and_existing_destination_are_never_overwritten(self):
        for fault in ('source','manifest','destination'):
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);source=root/'source';source.mkdir();asset,plan,_=fixtures.ResourcePartTests().fixture(source)
                dest=root/'dest'
                if fault=='source':(source/'part-00001.bin').write_bytes(b'corrupted')
                elif fault=='manifest':
                    plan=copy.deepcopy(plan);plan['parts'][1]['offset']+=1;(source/'manifest.json').write_text(json.dumps(plan))
                else:dest.mkdir();(dest/'part-00000.bin').write_bytes(b'prior data')
                with self.assertRaises(ValueError):stage_verified_parts(source,dest,asset)
                if fault=='destination':self.assertEqual((dest/'part-00000.bin').read_bytes(),b'prior data')
                self.assertFalse(list(dest.glob('.part-staging-*')))

    def test_slurm_controller_records_partial_resource_scope_and_rejects_low_space(self):
        file=Path(__file__).resolve().parents[1]/'scripts/stage_model_parts.py'
        spec=importlib.util.spec_from_file_location('tiny_resource_stage',file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source';source.mkdir();asset,_,_=fixtures.ResourcePartTests().fixture(source)
            (source/'part-00001.bin').unlink();manifest=root/'assets.json';manifest.write_text(json.dumps({'assets':[asset]}))
            previous=Path.cwd()
            try:
                os.chdir(root);argv=['stage','--source-directory',str(source),'--destination-directory',str(root/'dest'),
                    '--asset-manifest',str(manifest),'--run-id','tiny']
                with patch.dict(os.environ,SLURM_JOB_ID='synthetic',EMFM_JOB_SOURCE_COMMIT='d'*40),patch('sys.argv',argv),contextlib.redirect_stdout(io.StringIO()):
                    with patch('shutil.disk_usage',return_value=type('Space',(),{'free':1})()):
                        with self.assertRaises(ValueError):module.main()
                    self.assertFalse(Path('runs').exists());module.main()
                done=json.loads(Path('runs/resource-staging/tiny/completed.json').read_text())
                self.assertFalse(done['full_model_adopted']);self.assertEqual(done['missing_indices'],[1])
                self.assertEqual(done['job_id'],'synthetic')
            finally:os.chdir(previous)

    def test_source_destination_and_manifest_symlinks_refuse_before_adoption(self):
        for location in ('source','source-manifest','source-part','destination-part'):
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);source=root/'source';source.mkdir();asset,_,_=fixtures.ResourcePartTests().fixture(source);dest=root/'dest'
                candidate={'source':source,'source-manifest':source/'manifest.json',
                    'source-part':source/'part-00000.bin','destination-part':dest/'part-00000.bin'}[location]
                original=Path.is_symlink
                with patch.object(Path,'is_symlink',lambda p:p==candidate or original(p)):
                    with self.assertRaises(ValueError):stage_verified_parts(source,dest,asset)
                self.assertFalse((dest/'part-00000.bin').exists())


if __name__=='__main__':unittest.main()
