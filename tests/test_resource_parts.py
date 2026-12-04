import copy
import contextlib
import hashlib
import json
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from emfm.data.resource_parts import assemble_checked_parts


class ResourcePartTests(unittest.TestCase):
    def fixture(self, root):
        payload = b'publisher model resource bytes 0123456789'
        asset = {'filename': 'model.safetensors', 'size': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
        parts = []
        for index, offset in enumerate(range(0, len(payload), 9)):
            data = payload[offset:offset+9]
            (root / f'part-{index:05d}.bin').write_bytes(data)
            parts.append({'index': index, 'offset': offset, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
        plan = {'source_asset': asset, 'chunk_bytes': 9, 'parts': parts}
        (root / 'manifest.json').write_text(json.dumps(plan))
        return asset, plan, payload

    def test_complete_tail_and_existing_formal_asset_full_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);asset, _, payload = self.fixture(root);target=root/'formal'/asset['filename']
            before={p.name:p.read_bytes() for p in root.glob('part-*.bin')}
            result=assemble_checked_parts(root,target,asset)
            self.assertTrue(result['full_publisher_sha256_verified']);self.assertFalse(result['already_present'])
            self.assertEqual(target.read_bytes(),payload)
            self.assertTrue(assemble_checked_parts(root,target,asset)['already_present'])
            self.assertEqual(before,{p.name:p.read_bytes() for p in root.glob('part-*.bin')})
            self.assertEqual(list(target.parent.iterdir()),[target])

    def test_corruption_missing_offsets_and_publisher_mismatch_never_publish(self):
        for fault in ('missing','corrupt','offset','publisher','truncated-manifest'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);asset,plan,_=self.fixture(root);target=root/'formal'/asset['filename']
                if fault=='missing':(root/'part-00001.bin').unlink()
                if fault=='corrupt':(root/'part-00001.bin').write_bytes(b'corrupted')
                if fault=='offset':plan['parts'][1]['offset']+=1
                if fault=='publisher':asset['sha256']='0'*64;plan['source_asset']=copy.deepcopy(asset)
                if fault=='truncated-manifest':plan['parts'].pop()
                (root/'manifest.json').write_text(json.dumps(plan))
                before={p.name:p.read_bytes() for p in root.glob('part-*.bin')}
                with self.assertRaises(ValueError):assemble_checked_parts(root,target,asset)
                self.assertFalse(target.exists());self.assertFalse(list(target.parent.glob('*.assembling-*')))
                self.assertEqual(before,{p.name:p.read_bytes() for p in root.glob('part-*.bin')})

    def test_existing_different_asset_and_unsafe_manifest_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);asset,plan,_=self.fixture(root);target=root/asset['filename'];target.write_bytes(b'prior formal model')
            with self.assertRaisesRegex(ValueError,'overwrite'):assemble_checked_parts(root,target,asset)
            self.assertEqual(target.read_bytes(),b'prior formal model')
            unsafe={**asset,'filename':'../model.safetensors'}
            with self.assertRaisesRegex(ValueError,'safe'):assemble_checked_parts(root,target,unsafe)
            plan['source_asset']={**asset,'sha256':'0'*64};(root/'manifest.json').write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'exact publisher'):assemble_checked_parts(root,target,asset)

    def test_unadopted_partial_inputs_still_require_complete_hashes_and_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);asset,_,payload=self.fixture(root);target=root/'formal'/asset['filename']
            for path in root.glob('part-*.bin'):path.rename(Path(str(path)+'.sftp-partial'))
            before={p.name:p.read_bytes() for p in root.glob('*.sftp-partial')}
            with self.assertRaisesRegex(ValueError,'suffix'):assemble_checked_parts(root,target,asset,part_suffix='../bad')
            result=assemble_checked_parts(root,target,asset,part_suffix='.bin.sftp-partial')
            self.assertTrue(result['full_publisher_sha256_verified']);self.assertEqual(target.read_bytes(),payload)
            self.assertEqual(before,{p.name:p.read_bytes() for p in root.glob('*.sftp-partial')})

    def test_slurm_entry_validates_metadata_before_adopting_and_records_resource_scope(self):
        path=Path(__file__).resolve().parents[1]/'scripts/assemble_model_parts.py'
        spec=importlib.util.spec_from_file_location('assemble_resource_entry',path)
        entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory);root=Path('parts');root.mkdir();asset,_,payload=self.fixture(root)
                model=Path('models/tiny');model.mkdir(parents=True);metadata=b'{"tiny":true}'
                (model/'config.json').write_bytes(metadata)
                plan={'assets':[asset,{'filename':'config.json','size':len(metadata),'sha256':hashlib.sha256(metadata).hexdigest()}]}
                Path('assets.json').write_text(json.dumps(plan))
                argv=['assemble','--parts-directory','parts','--model-dir',str(model),'--asset-manifest','assets.json','--run-id','tiny']
                with patch.dict(os.environ,SLURM_JOB_ID='synthetic',EMFM_JOB_SOURCE_COMMIT='synthetic'),patch('sys.argv',argv),contextlib.redirect_stdout(io.StringIO()):
                    (model/'config.json').write_bytes(b'bad')
                    with self.assertRaisesRegex(ValueError,'metadata'):entry.main()
                    self.assertFalse((model/asset['filename']).exists());self.assertFalse(Path('runs').exists())
                    (model/'config.json').write_bytes(metadata);entry.main()
                done=json.loads(Path('runs/resource-adoption/tiny/completed.json').read_text())
                self.assertEqual(done['commit'],'synthetic');self.assertEqual((model/asset['filename']).read_bytes(),payload)
                self.assertTrue(done['model']['full_publisher_sha256_verified']);self.assertIn('no model loading',done['scope'])
                for path in root.glob('part-*.bin'):path.rename(Path(str(path)+'.sftp-partial'))
                second=Path('models/tiny-incoming');second.mkdir();(second/'config.json').write_bytes(metadata)
                argv=['assemble','--parts-directory','parts','--model-dir',str(second),'--asset-manifest','assets.json','--run-id','incoming','--incoming-parts']
                with patch.dict(os.environ,SLURM_JOB_ID='synthetic',EMFM_JOB_SOURCE_COMMIT='synthetic'),patch('sys.argv',argv),contextlib.redirect_stdout(io.StringIO()):entry.main()
                done=json.loads(Path('runs/resource-adoption/incoming/completed.json').read_text())
                self.assertTrue(done['incoming_parts']);self.assertEqual((second/asset['filename']).read_bytes(),payload)
            finally:os.chdir(previous)
