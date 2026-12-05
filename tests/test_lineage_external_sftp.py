import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1];DIRECTORY=ROOT/'scripts/lineage_external_sftp'
spec=importlib.util.spec_from_file_location('external_sftp_fixture',DIRECTORY/'stage.py')
stage=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage)


class ExternalSFTPTests(unittest.TestCase):
    def receipt(self):
        asset={'name':'cells.h5ad','size':6,'url':'https://author.invalid/file','etag':'"version"'};sha='a'*64
        return {'asset':asset,'source_sha256':sha,'source_size':6,'transport':'sftp','complete':True,
            'uploaded_bytes':6,'remote_temp_basename':stage.staging_name(sha)},asset,sha

    def test_SHA_derived_name_rejects_unsafe_or_partial_hash(self):
        self.assertEqual(stage.staging_name('a'*64),'cells.h5ad.sftp-'+('a'*16)+'.part')
        for value in ['a'*63,'../anything','A'*64,None]:
            with self.assertRaises(ValueError):stage.staging_name(value)

    def test_complete_receipt_exact_source_and_temporary_path(self):
        receipt,asset,sha=self.receipt();self.assertEqual(stage.validate_stage(receipt,asset,sha),stage.staging_name(sha))
        for change in [{'source_sha256':'b'*64},{'source_size':5},{'asset':{}},{'remote_temp_basename':'../other'}]:
            with self.assertRaises(ValueError):stage.validate_stage({**receipt,**change},asset,sha)

    def test_incomplete_transfer_or_other_protocol_not_accepted(self):
        receipt,asset,sha=self.receipt()
        for change in [{'complete':False},{'uploaded_bytes':5},{'transport':'scp'},{'complete':1}]:
            with self.assertRaises(ValueError):stage.validate_stage({**receipt,**change},asset,sha)

    def test_fixed_optional_protocol_and_strict_Slurm_source_guards(self):
        plan=json.loads((ROOT/'configs/lineage-external-sftp-v1.json').read_text());self.assertEqual(plan['transport'],'sftp')
        args=[sys.executable,str(DIRECTORY/'run_finalize.py'),'--staging-receipt','not-read','--expected-asset-sha256','a'*64,
            '--storage-root','not-read','--run-id','not-created','--expected-source','not-used']
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run(args,env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)
        env.update(SLURM_JOB_ID='tiny_guard_only',EMFM_JOB_SOURCE_COMMIT='different')
        result=subprocess.run(args,env=env,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn('Exact submitted source required',result.stderr)


if __name__=='__main__':unittest.main()
