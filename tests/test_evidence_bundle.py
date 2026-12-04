from contextlib import contextmanager,redirect_stdout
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
from emfm.infrastructure.evidence import bundle_platform_evidence


class EvidenceBundleTests(unittest.TestCase):
    @contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            previous=Path.cwd()
            try:
                os.chdir(directory);Path('logs').mkdir();Path('out').mkdir();jobs={}
                for j,family in enumerate(('classical','state-se600m','state-se100m','geneformer-v1')):
                    job=str(j);root=Path(family);root.mkdir()
                    config={'commit':'a'*40,'job_id':job,'family':family,'trained_cases':80,'target_folds':160,'protocol_sha256':'p'*64}
                    (root/'config.json').write_text(json.dumps(config));(root/'data.bin').write_bytes(b'opaque\x00fixture')
                    done={**config,'config_sha256':sha256_file(root/'config.json'),'artifacts':{
                        'data.bin':{'size':14,'sha256':sha256_file(root/'data.bin')}}}
                    (root/'completed.json').write_text(json.dumps(done))
                    Path('logs/job-'+job+'-status.json').write_text(json.dumps({'exit_code':0,'source_commit':'a'*40,'job_id':job}))
                    jobs[family]={'output':str(root),'job_id':job}
                receipt=Path('submission.json');receipt.write_text(json.dumps({'source_commit':'a'*40,
                    'protocol_sha256':'p'*64,'trained_cases_per_family':80,'target_folds_per_family':160,'jobs':jobs}))
                yield receipt,Path('out/bundle.zip')
            finally:os.chdir(previous)

    def test_full_opaque_bundle_and_no_overwrite(self):
        with self.fixture() as (receipt,target):
            result=bundle_platform_evidence(receipt,target)
            self.assertEqual(result['records'],17);self.assertEqual(result['sha256'],sha256_file(target))
            with zipfile.ZipFile(target) as archive:
                records=json.loads(archive.read('source-manifest.json'));self.assertEqual(len(records),17)
                for r in records:
                    value=archive.read(r['archive']);self.assertEqual(len(value),r['size'])
                    import hashlib
                    self.assertEqual(hashlib.sha256(value).hexdigest(),r['sha256'])
            with self.assertRaises(FileExistsError):bundle_platform_evidence(receipt,target)

    def test_nonzero_scope_corrupt_unsafe_and_source_mismatch_refused(self):
        for fault in ('exit','scope','corrupt','unsafe','commit'):
            with self.fixture() as (receipt,target):
                if fault in ('exit','commit'):
                    p=Path('logs/job-0-status.json');value=json.loads(p.read_text());value['exit_code' if fault=='exit' else 'source_commit']=1 if fault=='exit' else 'bad';p.write_text(json.dumps(value))
                elif fault=='scope':
                    value=json.loads(receipt.read_text());del value['jobs']['geneformer-v1'];receipt.write_text(json.dumps(value))
                elif fault=='corrupt':Path('classical/data.bin').write_bytes(b'corrupt')
                else:
                    p=Path('classical/completed.json');value=json.loads(p.read_text());value['artifacts']['../outside']=value['artifacts'].pop('data.bin');p.write_text(json.dumps(value))
                with self.assertRaises(ValueError):bundle_platform_evidence(receipt,target)
                self.assertFalse(target.exists())

    def test_tiny_slurm_controller_and_own_full_archive_manifest(self):
        path=Path(__file__).resolve().parents[1]/'scripts/bundle_platform_evidence.py'
        spec=importlib.util.spec_from_file_location('tiny_bundle',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with self.fixture() as (receipt,target),patch.dict(os.environ,{'SLURM_JOB_ID':'bundle','EMFM_JOB_SOURCE_COMMIT':'b'*40}),\
                patch('sys.argv',['bundle','--submission-receipt',str(receipt),'--run-id','tiny']),redirect_stdout(io.StringIO()):
            module.main();root=Path('runs/evidence/tiny');done=json.loads((root/'completed.json').read_text())
            self.assertEqual(done['config_sha256'],sha256_file(root/'config.json'))
            self.assertEqual(done['bundle']['records'],17)
            self.assertEqual(done['artifacts']['full-evidence.zip']['sha256'],sha256_file(root/'full-evidence.zip'))


if __name__=='__main__':unittest.main()
