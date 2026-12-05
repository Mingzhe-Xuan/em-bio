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
import hashlib

from emfm.data.download import sha256_file
from emfm.infrastructure.evidence import bundle_pseudomixture_evidence


class PseudoEvidenceTests(unittest.TestCase):
    @contextmanager
    def fixture(self):
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                Path('logs').mkdir();Path('out').mkdir();jobs={}
                for j,dataset in enumerate(('cellbench','gse220605')):
                    job=str(j);root=Path(dataset);root.mkdir()
                    config={'commit':'a'*40,'job_id':job,'family':'raw-expression','dataset':dataset,'protocol_sha256':'p'*64}
                    (root/'config.json').write_text(json.dumps(config));(root/'data.bin').write_bytes(b'opaque\x00fixture')
                    done={**config,'eligible_folds':8 if j==0 else 6,'config_sha256':sha256_file(root/'config.json'),
                        'artifacts':{'data.bin':{'size':14,'sha256':sha256_file(root/'data.bin')}}}
                    (root/'completed.json').write_text(json.dumps(done))
                    Path('logs/job-'+job+'-status.json').write_text(json.dumps({'exit_code':0,'source_commit':'a'*40,'job_id':job}))
                    jobs[dataset]={'output':str(root),'job_id':job,'source_commit':'a'*40}
                receipt=Path('submission.json');receipt.write_text(json.dumps({'source_commit':'a'*40,'jobs':jobs,'sequential_gpu':True}))
                yield receipt,Path('out/bundle.zip')
            finally:os.chdir(previous)

    def test_full_package_and_all_member_sha_no_overwrite(self):
        with self.fixture() as (receipt,target):
            result=bundle_pseudomixture_evidence(receipt,target);self.assertEqual(result['records'],9)
            self.assertEqual(result['sha256'],sha256_file(target))
            with zipfile.ZipFile(target) as z:
                for record in json.loads(z.read('source-manifest.json')):
                    value=z.read(record['archive']);self.assertEqual(len(value),record['size'])
                    self.assertEqual(hashlib.sha256(value).hexdigest(),record['sha256'])
            with self.assertRaises(FileExistsError):bundle_pseudomixture_evidence(receipt,target)

    def test_actual_payload_cap_rejects_before_creating_archive(self):
        with self.fixture() as (receipt,target):
            with self.assertRaisesRegex(ValueError,'payload'):bundle_pseudomixture_evidence(receipt,target,maximum_payload_bytes=1)
            self.assertFalse(target.exists());self.assertFalse(target.with_suffix('.zip.partial').exists())

    def test_deflate_is_lossless_and_unknown_mode_refuses(self):
        with self.fixture() as (receipt,target):
            with self.assertRaisesRegex(ValueError,'compression'):
                bundle_pseudomixture_evidence(receipt,target,compression='unknown')
            self.assertFalse(target.exists());self.assertFalse(target.with_suffix('.zip.partial').exists())
            result=bundle_pseudomixture_evidence(receipt,target,compression='deflate')
            self.assertEqual(result['compression'],'deflate')
            with zipfile.ZipFile(target) as archive:
                for row in json.loads(archive.read('source-manifest.json')):
                    self.assertEqual(archive.getinfo(row['archive']).compress_type,zipfile.ZIP_DEFLATED)
                    value=archive.read(row['archive'])
                    self.assertEqual(len(value),row['size']);self.assertEqual(hashlib.sha256(value).hexdigest(),row['sha256'])

    def test_native_full_scope_and_gate_family_publisher_faults(self):
        for fault in (None,'gate','family','publisher','declared-family'):
            with self.fixture() as (receipt,target):
                plan=json.loads(receipt.read_text());plan['family']='geneformer-v1'
                if fault=='declared-family':plan['family']='geneformer-cancer104m'
                receipt.write_text(json.dumps(plan))
                for dataset in ('cellbench','gse220605'):
                    root=Path(dataset);config=json.loads((root/'config.json').read_text())
                    config.update(family='geneformer-v1',publisher_variant='Geneformer-V1-10M',publisher_manifest_sha256='m'*64)
                    if dataset=='gse220605' and fault=='family':config['family']='raw-expression'
                    if dataset=='gse220605' and fault=='publisher':config['publisher_manifest_sha256']='x'*64
                    (root/'config.json').write_text(json.dumps(config))
                    gate={'same_token_author_extractor_replay':not(dataset=='gse220605' and fault=='gate')}
                    (root/'native_pseudo_gate.json').write_text(json.dumps(gate))
                    (root/'native_pseudo_author_replay.npz').write_bytes(b'opaque-native-replay')
                    (root/'metrics.json').write_text('[]')
                    done=json.loads((root/'completed.json').read_text());done.update(config)
                    done['config_sha256']=sha256_file(root/'config.json');done['native_pseudo_author_replay_verified']=True
                    for name in ('native_pseudo_gate.json','native_pseudo_author_replay.npz','metrics.json'):
                        done['artifacts'][name]={'size':(root/name).stat().st_size,'sha256':sha256_file(root/name)}
                    (root/'completed.json').write_text(json.dumps(done))
                if fault:
                    with self.assertRaises(ValueError,msg=fault):bundle_pseudomixture_evidence(receipt,target)
                    self.assertFalse(target.exists())
                else:
                    result=bundle_pseudomixture_evidence(receipt,target,compression='deflate')
                    self.assertEqual(result['records'],15)
                    with zipfile.ZipFile(target) as archive:
                        for r in json.loads(archive.read('source-manifest.json')):
                            self.assertEqual(hashlib.sha256(archive.read(r['archive'])).hexdigest(),r['sha256'])

    def test_incomplete_failed_corrupt_unsafe_and_cross_protocol_refused(self):
        for fault in ('missing','exit','corrupt','unsafe','scope','protocol','commit'):
            with self.fixture() as (receipt,target):
                if fault=='missing':
                    p=json.loads(receipt.read_text());del p['jobs']['gse220605'];receipt.write_text(json.dumps(p))
                elif fault=='exit':
                    p=Path('logs/job-0-status.json');r=json.loads(p.read_text());r['exit_code']=1;p.write_text(json.dumps(r))
                elif fault=='corrupt':Path('cellbench/data.bin').write_bytes(b'changed')
                else:
                    p=Path('cellbench/completed.json');r=json.loads(p.read_text())
                    if fault=='unsafe':r['artifacts']['../outside']=r['artifacts'].pop('data.bin')
                    elif fault=='scope':r['eligible_folds']=7
                    elif fault=='protocol':r['protocol_sha256']='x'*64
                    else:r['commit']='b'*40
                    p.write_text(json.dumps(r))
                with self.assertRaises(ValueError,msg=fault):bundle_pseudomixture_evidence(receipt,target)
                self.assertFalse(target.exists())

    def test_complete_tiny_slurm_entry(self):
        path=Path(__file__).resolve().parents[1]/'scripts/bundle_pseudomixture_evidence.py'
        spec=importlib.util.spec_from_file_location('tiny_pseudo_bundle',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with self.fixture() as (receipt,target),patch.dict(os.environ,{'SLURM_JOB_ID':'bundle','EMFM_JOB_SOURCE_COMMIT':'b'*40}), \
                patch('sys.argv',['bundle','--submission-receipt',str(receipt),'--run-id','tiny','--durable-budget','phase.json']), \
                patch('shutil.disk_usage',return_value=type('Free',(),{'free':2**40})()),redirect_stdout(io.StringIO()):
            Path('phase.json').write_bytes((path.parents[1]/'configs/durable-output-phase-v1.json').read_bytes())
            module.main();root=Path('runs/evidence/tiny');done=json.loads((root/'completed.json').read_text())
            self.assertEqual(done['durable_output_budget']['kind'],'pseudomixture-evidence')
            self.assertEqual(done['config_sha256'],sha256_file(root/'config.json'))
            self.assertEqual(done['artifacts']['full-evidence.zip']['sha256'],sha256_file(root/'full-evidence.zip'))


if __name__=='__main__':unittest.main()
