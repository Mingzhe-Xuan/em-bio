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

import test_resource_parts as fixtures
from emfm.data.download import sha256_file
from emfm.infrastructure.resource_pruning import prune_assembled_parts

ROOT=Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def fixture():
    previous=Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        try:
            os.chdir(directory);parts=Path('cache/tiny/parts');parts.mkdir(parents=True)
            asset,plan,payload=fixtures.ResourcePartTests().fixture(parts)
            model=Path('models/tiny/model.safetensors');model.parent.mkdir(parents=True);model.write_bytes(payload)
            proof={'full_publisher_sha256_verified':True,'size':asset['size'],'sha256':asset['sha256']}
            (parts/'part-00000.bin.sftp-partial').write_bytes(b'old prefix');(parts/'other.txt').write_text('keep')
            yield parts,model,asset,plan,proof
        finally:os.chdir(previous)


class ResourcePruningTests(unittest.TestCase):
    def test_complete_and_declared_subset_retain_formal_model_manifest_and_incoming(self):
        for complete in (True,False):
            with self.subTest(complete=complete),fixture() as (parts,model,asset,plan,proof):
                if not complete:(parts/'part-00001.bin').unlink()
                before={p.name:p.read_bytes() for p in parts.iterdir()};weights=model.read_bytes();pre=[]
                result=prune_assembled_parts(Path.cwd(),parts,model,asset,proof,pre.append,require_complete=complete)
                self.assertEqual(len(pre),1);self.assertEqual(result['verified_bytes'],sum(len(v) for n,v in before.items() if n.endswith('.bin')))
                self.assertTrue(result['removed_only_verified_formal_parts']);self.assertFalse(list(parts.glob('part-*.bin')))
                self.assertEqual(model.read_bytes(),weights)
                for name,value in before.items():
                    if not name.endswith('.bin'):self.assertEqual((parts/name).read_bytes(),value)

    def test_corrupt_model_part_proof_plan_unknown_formal_and_missing_complete_refuse_before_any_unlink(self):
        for fault in ('model','part','proof','offset','asset','unknown','missing'):
            with self.subTest(fault=fault),fixture() as (parts,model,asset,plan,proof):
                if fault=='model':model.write_bytes(b'changed')
                if fault=='part':(parts/'part-00001.bin').write_bytes(b'changed')
                if fault=='proof':proof['sha256']='0'*64
                if fault=='offset':plan['parts'][1]['offset']+=1;(parts/'manifest.json').write_text(json.dumps(plan))
                if fault=='asset':asset={**asset,'sha256':'0'*64}
                if fault=='unknown':(parts/'part-99999.bin').write_bytes(b'unknown')
                if fault=='missing':(parts/'part-00001.bin').unlink()
                before={p.name:p.read_bytes() for p in parts.iterdir()}
                with self.assertRaises(ValueError):prune_assembled_parts(Path.cwd(),parts,model,asset,proof,lambda _:None)
                self.assertEqual({p.name:p.read_bytes() for p in parts.iterdir()},before)

    def test_scope_symlink_and_postpreflight_changes_refuse(self):
        with fixture() as (parts,model,asset,plan,proof):
            for path in (Path('../outside'),Path.cwd()/parts,Path('models/not-cache')):
                with self.assertRaises(ValueError):prune_assembled_parts(Path.cwd(),path,model,asset,proof,lambda _:None)
            with patch.object(Path,'is_symlink',return_value=True):
                with self.assertRaisesRegex(ValueError,'Symlink'):prune_assembled_parts(Path.cwd(),parts,model,asset,proof,lambda _:None)
            original_stat=Path.stat
            def foreign_model(path,*args,**kwargs):
                value=original_stat(path,*args,**kwargs)
                return os.stat_result((*value[:4],value.st_uid+1,*value[5:])) if path.name=='model.safetensors' else value
            with patch.object(Path,'stat',foreign_model):
                with self.assertRaisesRegex(ValueError,'Owned'):prune_assembled_parts(Path.cwd(),parts,model,asset,proof,lambda _:None)
            before={p.name:p.read_bytes() for p in parts.iterdir()}
            def mutate(_):model.write_bytes(b'changed after durable preflight')
            with self.assertRaisesRegex(ValueError,'after preflight'):prune_assembled_parts(Path.cwd(),parts,model,asset,proof,mutate)
            self.assertEqual({p.name:p.read_bytes() for p in parts.iterdir()},before)

    def test_manifest_or_part_changed_after_preflight_leaves_every_formal_part_present(self):
        for name in ('manifest.json','part-00001.bin'):
            with self.subTest(name=name),fixture() as (parts,model,asset,plan,proof):
                before={p.name for p in parts.iterdir()}
                def mutate(_):(parts/name).write_bytes(b'changed after durable preflight')
                with self.assertRaisesRegex(ValueError,'after preflight'):
                    prune_assembled_parts(Path.cwd(),parts,model,asset,proof,mutate)
                self.assertEqual({p.name for p in parts.iterdir()},before)

    def test_preflight_failure_never_deletes_parts(self):
        with fixture() as (parts,model,asset,plan,proof):
            before={p.name:p.read_bytes() for p in parts.iterdir()}
            def fail(_):raise OSError('No durable preflight')
            with self.assertRaises(OSError):prune_assembled_parts(Path.cwd(),parts,model,asset,proof,fail)
            self.assertEqual({p.name:p.read_bytes() for p in parts.iterdir()},before)

    def test_slurm_entry_persists_exact_preflight_and_completion_hash(self):
        spec=importlib.util.spec_from_file_location('prune_parts_entry',ROOT/'scripts/prune_assembled_parts.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with fixture() as (parts,model,asset,_,proof):
            Path('assets.json').write_text(json.dumps({'assets':[asset]}))
            Path('plan.json').write_text(json.dumps({'asset_manifest':'assets.json','model':model.as_posix(),
                'directories':[{'path':parts.as_posix(),'require_complete':True}]}))
            argv=['prune','--plan','plan.json','--backup-proof-json',json.dumps(proof),'--run-id','tiny']
            with patch.dict(os.environ,SLURM_JOB_ID='tiny',EMFM_JOB_SOURCE_COMMIT='a'*40),patch('sys.argv',argv),contextlib.redirect_stdout(io.StringIO()):module.main()
            out=Path('runs/resource-staging/tiny');done=json.loads((out/'completed.json').read_text())
            self.assertEqual(done['config_sha256'],sha256_file(out/'config.json'))
            self.assertTrue(done['results'][0]['removed_only_verified_formal_parts'])
            self.assertEqual(sha256_file(out/'verified-before-unlink-0.json'),done['artifacts']['verified-before-unlink-0.json']['sha256'])
            self.assertEqual(sha256_file(model),asset['sha256'])


if __name__=='__main__':unittest.main()
