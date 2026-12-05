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
from emfm.infrastructure.evidence import bundle_cancer_evidence


class CancerEvidenceTests(unittest.TestCase):
    @contextmanager
    def fixture(self):
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                Path('logs').mkdir();Path('out').mkdir();Path('configs').mkdir()
                assets=Path('configs/geneformer-v2-104m-cancer-assets.json');assets.write_text('{"fixture":true}')
                Path('configs/geneformer-cancer-recovery-v1.json').write_text('{"fixture":true}')
                parts=Path('cache/gfcancer-durable-v1/parts/manifest.json');parts.parent.mkdir(parents=True);parts.write_text('{"fixture":true}')
                keys=['http-recovery','assembly']+[d+'-'+s for d in ('gse220605','cellbench') for s in ('integration','encoding','readout')];jobs={}
                for i,key in enumerate(keys):
                    job=str(i);root=Path(key);root.mkdir();config={'commit':'a'*40,'job_id':job};extra={};artifacts=[]
                    if key=='http-recovery':
                        config['parts_manifest_sha256']=sha256_file(parts);extra.update(all_part_hashes_verified=True,total_parts=200,full_model_adopted=False)
                    elif key=='assembly':
                        config['asset_manifest_sha256']=sha256_file(assets)
                        extra['model']={'full_publisher_sha256_verified':True,'sha256':'827738139bfed4bafa9d1f3df7c6146da2e3b85f7225076adc32c6eda0ba4357','size':417571156}
                    else:
                        dataset,stage=key.rsplit('-',1);config.update(dataset=dataset,model_version='V2',asset_manifest_sha256=sha256_file(assets))
                        if stage=='integration':extra['native_loader_replay_verified']=True;artifacts=['native_replay.npz']
                        elif stage=='encoding':extra['native_replay_verified']=True;artifacts=['embeddings.npz','axes.npz','loading.json']
                        else:extra['eligible_folds']=8 if dataset=='cellbench' else 6;artifacts=['metrics.jsonl']
                    (root/'config.json').write_text(json.dumps(config));members={}
                    for name in artifacts:
                        p=root/name;p.write_bytes(b'opaque fixture bytes');members[name]={'size':p.stat().st_size,'sha256':sha256_file(p)}
                    done={**config,**extra,'config_sha256':sha256_file(root/'config.json'),'artifacts':members}
                    (root/'completed.json').write_text(json.dumps(done));Path('logs/job-'+job+'-status.json').write_text(json.dumps({'job_id':job,'exit_code':0,'source_commit':'a'*40}))
                    jobs[key]={'job_id':job,'source_commit':'a'*40,'output':str(root)}
                receipt=Path('receipt.json');receipt.write_text(json.dumps({'source_commit':'a'*40,'sequential_gpu':True,'jobs':jobs}))
                yield receipt,Path('out/full.zip')
            finally:os.chdir(previous)

    def test_exact_full_chain_package_and_each_member_sha(self):
        with self.fixture() as (receipt,target):
            result=bundle_cancer_evidence(receipt,target);self.assertEqual(result['records'],38)
            self.assertEqual(result['sha256'],sha256_file(target))
            with zipfile.ZipFile(target) as z:
                for record in json.loads(z.read('source-manifest.json')):
                    value=z.read(record['archive']);self.assertEqual(len(value),record['size']);self.assertEqual(hashlib.sha256(value).hexdigest(),record['sha256'])
            with self.assertRaises(FileExistsError):bundle_cancer_evidence(receipt,target)

    def test_sftp_acquisition_requires_same_full_publisher_assembly_and_native_chain(self):
        with self.fixture() as (receipt,target):
            plan=json.loads(receipt.read_text());del plan['jobs']['http-recovery'];receipt.write_text(json.dumps(plan))
            result=bundle_cancer_evidence(receipt,target);self.assertEqual(result['records'],35)
            with zipfile.ZipFile(target) as archive:
                self.assertIn('assembly/completed.json',archive.namelist());self.assertNotIn('http-recovery/completed.json',archive.namelist())
                model=json.loads(archive.read('assembly/completed.json'))['model']
                self.assertTrue(model['full_publisher_sha256_verified']);self.assertEqual(model['size'],417571156)

    def test_incomplete_nonzero_native_publisher_folds_artifact_or_manifest_refuses(self):
        for fault in ('missing','exit','native','publisher','folds','corrupt','manifest','omit','unsafe'):
            with self.fixture() as (receipt,target):
                if fault=='missing':
                    r=json.loads(receipt.read_text());del r['jobs']['cellbench-readout'];receipt.write_text(json.dumps(r))
                elif fault=='exit':
                    p=Path('logs/job-0-status.json');r=json.loads(p.read_text());r['exit_code']=1;p.write_text(json.dumps(r))
                elif fault=='corrupt':Path('cellbench-encoding/embeddings.npz').write_bytes(b'bad')
                elif fault=='manifest':Path('cache/gfcancer-durable-v1/parts/manifest.json').write_text('changed')
                else:
                    key={'native':'gse220605-integration','publisher':'assembly','folds':'cellbench-readout','omit':'cellbench-encoding','unsafe':'cellbench-readout'}[fault]
                    p=Path(key)/'completed.json';r=json.loads(p.read_text())
                    if fault=='native':r['native_loader_replay_verified']=False
                    elif fault=='publisher':r['model']['sha256']='b'*64
                    elif fault=='folds':r['eligible_folds']=7
                    elif fault=='omit':r['artifacts'].pop('axes.npz')
                    else:r['artifacts']['../outside']=r['artifacts']['metrics.jsonl']
                    p.write_text(json.dumps(r))
                with self.assertRaises(ValueError,msg=fault):bundle_cancer_evidence(receipt,target)
                self.assertFalse(target.exists())

    def test_complete_tiny_slurm_controller(self):
        path=Path(__file__).resolve().parents[1]/'scripts/bundle_cancer_evidence.py'
        spec=importlib.util.spec_from_file_location('tiny_cancer_bundle',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with self.fixture() as (receipt,target),patch.dict(os.environ,{'SLURM_JOB_ID':'bundle','EMFM_JOB_SOURCE_COMMIT':'b'*40}), \
                patch('sys.argv',['entry','--submission-receipt',str(receipt),'--run-id','tiny','--durable-budget','phase.json']), \
                patch('shutil.disk_usage',return_value=type('Free',(),{'free':2**40})()),redirect_stdout(io.StringIO()):
            Path('phase.json').write_bytes((path.parents[1]/'configs/durable-output-phase-v1.json').read_bytes())
            module.main();root=Path('runs/evidence/tiny');done=json.loads((root/'completed.json').read_text())
            self.assertEqual(done['durable_output_budget']['kind'],'cancer-evidence')
            self.assertEqual(done['config_sha256'],sha256_file(root/'config.json'))
            self.assertEqual(done['artifacts']['full-evidence.zip']['sha256'],sha256_file(root/'full-evidence.zip'))


if __name__=='__main__':unittest.main()
