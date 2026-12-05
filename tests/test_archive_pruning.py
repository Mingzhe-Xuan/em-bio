from contextlib import contextmanager,redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from emfm.data.download import sha256_file
from emfm.infrastructure.archive_pruning import prune_verified_archive

ROOT=Path(__file__).resolve().parents[1]


class ArchivePruningTests(unittest.TestCase):
    @contextmanager
    def fixture(self):
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                root=Path.cwd();folder=root/'runs/evidence/transport';folder.mkdir(parents=True)
                sources=root/'runs/source';sources.mkdir();records=[]
                for i in range(2):
                    source=sources/('file'+str(i)+'.bin');source.write_bytes(('opaque'+str(i)).encode())
                    records.append({'archive':'source/'+source.name,'source':str(source),
                                    'size':source.stat().st_size,'sha256':sha256_file(source)})
                target=folder/'full-evidence.zip'
                with zipfile.ZipFile(target,'x') as z:
                    for row in records:z.write(row['source'],row['archive'])
                    z.writestr('source-manifest.json',json.dumps(records))
                expected={'job_id':'old','source_commit':'a'*40,'size':target.stat().st_size,'sha256':sha256_file(target),'records':2}
                c={'commit':'a'*40,'job_id':'old'};(folder/'config.json').write_text(json.dumps(c))
                done={**c,'config_sha256':sha256_file(folder/'config.json'),'bundle':{**expected,'path':str(target)},
                      'artifacts':{'full-evidence.zip':{'size':expected['size'],'sha256':expected['sha256']}}}
                (folder/'completed.json').write_text(json.dumps(done));Path('logs').mkdir()
                Path('logs/job-old-status.json').write_text(json.dumps({'exit_code':0,'job_id':'old','source_commit':'a'*40}))
                index=[{k:r[k] for k in ('archive','size','sha256')} for r in records]
                proof={k:expected[k] for k in ('size','sha256','records','source_commit')}
                proof.update(whole_archive_sha256_verified=True,all_member_sha256_verified=True,
                             canonical_member_index_sha256=hashlib.sha256(json.dumps(index,sort_keys=True,separators=(',',':')).encode()).hexdigest())
                yield root,target,expected,proof
            finally:os.chdir(previous)

    def test_exact_single_transport_removal_retains_all_original_sources(self):
        with self.fixture() as (root,target,expected,proof):
            events=[];result=prune_verified_archive(root,target.relative_to(root),expected,proof,events.append)
            self.assertFalse(target.exists());self.assertTrue(result['removed_only_transport_archive'])
            self.assertEqual(result['source_records_retained_and_verified'],2);self.assertEqual(len(events),1)
            self.assertEqual(len(list((root/'runs/source').iterdir())),2)
            self.assertTrue((target.parent/'completed.json').exists())

    def test_bad_backup_source_status_or_member_index_refuses_before_unlink(self):
        for fault in ('proof','hash','source','status','index'):
            with self.fixture() as (root,target,expected,proof):
                if fault=='proof':proof['all_member_sha256_verified']=False
                elif fault=='hash':expected['sha256']='0'*64
                elif fault=='source':(root/'runs/source/file0.bin').write_bytes(b'changed')
                elif fault=='status':Path('logs/job-old-status.json').write_text('{"exit_code":1}')
                else:proof['canonical_member_index_sha256']='0'*64
                with self.assertRaises(ValueError,msg=fault):prune_verified_archive(root,target.relative_to(root),expected,proof,lambda _:None)
                self.assertTrue(target.exists())

    def test_unsafe_target_and_post_preflight_mutation_refuse(self):
        with self.fixture() as (root,target,expected,proof):
            for name in ('../full-evidence.zip','models/full-evidence.zip',str(target)):
                with self.assertRaises(ValueError):prune_verified_archive(root,name,expected,proof,lambda _:None)
            def change(_):
                with target.open('ab') as f:f.write(b'new bytes')
            with self.assertRaisesRegex(ValueError,'changed'):prune_verified_archive(root,target.relative_to(root),expected,proof,change)
            self.assertTrue(target.exists());self.assertEqual(len(list((root/'runs/source').iterdir())),2)

    def test_slurm_entry_writes_durable_preflight_and_completion(self):
        spec=importlib.util.spec_from_file_location('tiny_archive_prune',ROOT/'scripts/prune_adopted_archive.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with self.fixture() as (root,target,expected,proof):
            plan={'archive':target.relative_to(root).as_posix(),'expected':expected};Path('plan.json').write_text(json.dumps(plan))
            argv=['entry','--plan','plan.json','--backup-proof-json',json.dumps(proof),'--run-id','tiny']
            with patch.dict(os.environ,SLURM_JOB_ID='cleanup',EMFM_JOB_SOURCE_COMMIT='b'*40),patch('sys.argv',argv),redirect_stdout(io.StringIO()):module.main()
            output=Path('runs/resource-staging/tiny');done=json.loads((output/'completed.json').read_text())
            self.assertEqual(done['commit'],'b'*40);self.assertTrue(done['result']['removed_only_transport_archive'])
            self.assertEqual(done['config_sha256'],sha256_file(output/'config.json'))
            self.assertEqual(done['artifacts']['verified-before-unlink.json']['sha256'],sha256_file(output/'verified-before-unlink.json'))

    def test_symlink_detection_refuses_target_or_retained_source(self):
        original=Path.is_symlink
        for kind in ('target','source'):
            with self.fixture() as (root,target,expected,proof):
                bad=target if kind=='target' else root/'runs/source/file0.bin'
                with patch.object(Path,'is_symlink',autospec=True,side_effect=lambda p:p==bad or original(p)):
                    with self.assertRaises(ValueError):prune_verified_archive(root,target.relative_to(root),expected,proof,lambda _:None)
                self.assertTrue(target.exists())


if __name__=='__main__':unittest.main()
