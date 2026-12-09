from contextlib import redirect_stdout
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from emfm.infrastructure.model_parts import validate_plan, split_verified_prefix
from emfm.data.download import sha256_file

REPO = Path(__file__).resolve().parents[1]


def plan_for(payload, chunk=4):
    asset = dict(filename='model.safetensors', size=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    parts = [dict(index=i, offset=start, size=len(payload[start:start+chunk]),
                  sha256=hashlib.sha256(payload[start:start+chunk]).hexdigest())
             for i, start in enumerate(range(0, len(payload), chunk))]
    return dict(source_asset=asset, chunk_bytes=chunk, parts=parts), asset


class ModelPrefixPartsTests(unittest.TestCase):
    def test_verified_prefix_preserves_source_and_materializes_complete_parts_and_tail(self):
        payload = b'abcdefghijklmno';plan,asset = plan_for(payload)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);prefix=root/'original';prefix.write_bytes(payload[:10])
            result=split_verified_prefix(prefix,root/'parts',plan,asset,10,sha256_file(prefix))
            self.assertEqual(prefix.read_bytes(),payload[:10]);self.assertFalse(result['full_model_adopted'])
            self.assertEqual([p['complete_part'] for p in result['parts']],[True,True,False])
            self.assertEqual([p['size'] for p in result['parts']],[4,4,2])
            self.assertEqual(b''.join((root/'parts'/p['filename']).read_bytes() for p in result['parts']),payload[:10])
            for p in result['parts']:self.assertEqual(sha256_file(root/'parts'/p['filename']),p['sha256'])

    def test_identical_recovery_is_idempotent_and_full_prefix_needs_publisher_sha(self):
        payload=b'abcdefghijklmno';plan,asset=plan_for(payload)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);prefix=root/'original';prefix.write_bytes(payload)
            args=(prefix,root/'parts',plan,asset,len(payload),asset['sha256'])
            first=split_verified_prefix(*args);second=split_verified_prefix(*args)
            self.assertTrue(all(p['complete_part'] for p in second['parts']))
            self.assertTrue(all(p['reused'] for p in second['parts']))
            self.assertEqual([p['sha256'] for p in first['parts']],[p['sha256'] for p in second['parts']])
            with self.assertRaisesRegex(ValueError,'publisher hash'):
                split_verified_prefix(prefix,root/'wrong',plan,asset,len(payload),'0'*64)

    def test_wrong_prefix_hash_or_size_cannot_create_any_destination(self):
        payload=b'abcdefghijklmno';plan,asset=plan_for(payload)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);prefix=root/'original';prefix.write_bytes(payload[:10])
            for size,sha in [(10,'0'*64),(9,sha256_file(prefix))]:
                with self.assertRaises(ValueError):split_verified_prefix(prefix,root/'parts',plan,asset,size,sha)
                self.assertFalse((root/'parts').exists())

    def test_incomplete_overlapping_or_altered_plan_is_refused(self):
        plan,asset=plan_for(b'abcdefghijklmno')
        variants=[]
        p=copy.deepcopy(plan);p['parts'].pop();variants.append(p)
        p=copy.deepcopy(plan);p['parts'][1]['offset']=0;variants.append(p)
        p=copy.deepcopy(plan);p['parts'][0]['index']=True;variants.append(p)
        p=copy.deepcopy(plan);p['chunk_bytes']=2**22;variants.append(p)
        p=copy.deepcopy(plan);p['source_asset']['sha256']='0'*64;variants.append(p)
        for changed in variants:
            with self.assertRaises(ValueError):validate_plan(changed,asset)

    def test_existing_different_part_or_manifest_is_never_overwritten(self):
        payload=b'abcdefghijklmno';plan,asset=plan_for(payload)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);prefix=root/'original';prefix.write_bytes(payload[:10]);parts=root/'parts';parts.mkdir()
            target=parts/'part-00000.bin.sftp-partial';target.write_bytes(b'TRAP')
            with self.assertRaisesRegex(ValueError,'overwrite'):split_verified_prefix(prefix,parts,plan,asset,10,sha256_file(prefix))
            self.assertEqual(target.read_bytes(),b'TRAP');self.assertEqual(prefix.read_bytes(),payload[:10])
            (parts/'manifest.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'manifest'):split_verified_prefix(prefix,parts,plan,asset,10,sha256_file(prefix))
            self.assertEqual((parts/'manifest.json').read_text(),'{}')

    def test_symlink_sources_and_destinations_are_refused(self):
        payload=b'abcdefghijklmno';plan,asset=plan_for(payload)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);prefix=root/'original';prefix.write_bytes(payload[:10]);parts=root/'parts'
            original=Path.is_symlink
            for forbidden in [prefix,parts]:
                with patch.object(Path,'is_symlink',lambda p: p==forbidden or original(p)):
                    with self.assertRaisesRegex(ValueError,'regular'):split_verified_prefix(prefix,parts,plan,asset,10,sha256_file(prefix))

    def test_source_identity_change_after_hash_cannot_complete_the_split(self):
        payload=b'abcdefghijklmno';plan,asset=plan_for(payload)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);prefix=root/'original';prefix.write_bytes(payload[:10]);expected=sha256_file(prefix)
            changed=False
            def digest(path):
                nonlocal changed
                result=sha256_file(path)
                if Path(path)==prefix and not changed:
                    changed=True
                    with prefix.open('ab') as stream:stream.write(b'X')
                return result
            with patch('emfm.infrastructure.model_parts.sha256_file',side_effect=digest):
                with self.assertRaisesRegex(ValueError,'changed during'):split_verified_prefix(prefix,root/'parts',plan,asset,10,expected)

    def test_cli_requires_slurm_and_exact_source_before_reading_any_path(self):
        env={**os.environ,'PYTHONPATH':'src','PYTHONIOENCODING':'utf-8'};env.pop('SLURM_JOB_ID',None)
        args=[sys.executable,str(REPO/'scripts/model_parts/split_prefix.py'),'--manifest','missing',
              '--manifest-sha256','0'*64,'--prefix-size','1','--prefix-sha256','0'*64,
              '--storage-root','missing','--expected-source','a'*40,'--run-id','tiny']
        for wrong in [False,True]:
            if wrong:env.update(SLURM_JOB_ID='1',EMFM_JOB_SOURCE_COMMIT='b'*40)
            result=subprocess.run(args,env=env,capture_output=True,encoding='utf-8',timeout=20)
            self.assertNotEqual(result.returncode,0);self.assertIn('Slurm and exact source',result.stderr)
            self.assertNotIn('FileNotFoundError',result.stderr)

    def test_real_controller_outputs_complete_small_provenance_without_model_adoption(self):
        specification=importlib.util.spec_from_file_location('tiny_split_prefix',REPO/'scripts/model_parts/split_prefix.py')
        module=importlib.util.module_from_spec(specification);specification.loader.exec_module(module)
        asset=next(a for a in json.loads((REPO/'configs/geneformer-v2-316m-native-assets.json').read_text())['assets'] if a['filename']=='model.safetensors')
        chunk=2**21;parts=[]
        for i,start in enumerate(range(0,asset['size'],chunk)):
            parts.append(dict(index=i,offset=start,size=min(chunk,asset['size']-start),sha256='0'*64))
        plan=dict(source_asset=asset,chunk_bytes=chunk,parts=parts)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);folder=root/'cache/original316-canonical-parts-v1';folder.mkdir(parents=True)
            manifest=folder/'manifest.json';manifest.write_text(json.dumps(plan))
            prefix=root/'cache/original316-sftp-fallback-v1/part-00000.bin.sftp-partial'
            prefix.parent.mkdir();prefix.write_bytes(b'abcdefg');output=root/'output';output.mkdir()
            args=['split','--manifest',str(manifest),'--manifest-sha256',sha256_file(manifest),
                  '--prefix-size','7','--prefix-sha256',sha256_file(prefix),'--storage-root',str(root),
                  '--expected-source','a'*40,'--run-id','tiny']
            with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'a'*40}),\
                 patch('sys.argv',args),redirect_stdout(io.StringIO()),\
                 patch('emfm.infrastructure.persistent_workspace.validated_persistent_root',return_value=root),\
                 patch('emfm.infrastructure.persistent_workspace.persistent_task_output',return_value=(output,{})):
                module.main()
            done=json.loads((output/'completed.json').read_text());self.assertTrue(done['complete']);self.assertFalse(done['full_model_adopted'])
            self.assertEqual((folder/'part-00000.bin.sftp-partial').read_bytes(),b'abcdefg')
            self.assertEqual(prefix.read_bytes(),b'abcdefg')
            for name,info in done['artifacts'].items():self.assertEqual(sha256_file(output/name),info['sha256'])


if __name__=='__main__':unittest.main()
