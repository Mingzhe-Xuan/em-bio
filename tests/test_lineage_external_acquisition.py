import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parents[1];DIRECTORY=ROOT/'scripts/lineage_external_acquisition'
spec=importlib.util.spec_from_file_location('external_contract_fixture',DIRECTORY/'contract.py')
contract=importlib.util.module_from_spec(spec);spec.loader.exec_module(contract)


class ExternalAcquisitionTests(unittest.TestCase):
    def asset(self):return {'name':'tiny.bin','url':'https://author.invalid/tiny.bin','size':6,'etag':'"version-2"'}

    def header(self,status=200,length=6,extra=''):
        return 'HTTP/2 '+str(status)+'\r\nContent-Length: '+str(length)+'\r\nETag: "version-2"\r\nAccept-Ranges: bytes\r\n'+extra+'\r\n'

    def test_last_response_and_exact_full_or_suffix_range(self):
        header='HTTP/1.1 200 Connection established\r\n\r\n'+self.header()
        self.assertEqual(contract.response_contract(header,self.asset())['http_status'],200)
        self.assertEqual(contract.response_contract(self.header(),self.asset(),0)['content_length'],6)
        suffix=self.header(206,4,'Content-Range: bytes 2-5/6\r\n')
        self.assertEqual(contract.response_contract(suffix,self.asset(),2)['content_range'],'bytes 2-5/6')

    def test_reject_wrong_version_size_range_status_or_encoding(self):
        for text,offset in [(self.header().replace('version-2','wrong'),None),(self.header(length=5),None),
            (self.header(),2),(self.header(206,4,'Content-Range: bytes 1-4/6\r\n'),2),
            (self.header(extra='Content-Encoding: gzip\r\n'),None),(self.header(status=404),None)]:
            with self.assertRaises(ValueError):contract.response_contract(text,self.asset(),offset)

    def test_prefix_resume_requires_exact_identity_digest_and_verified_response(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'tiny.part';path.write_bytes(b'abc')
            digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
            marker={'asset':self.asset(),'prefix_bytes':3,'prefix_sha256':digest(path),'state':'partial_from_verified_response'}
            self.assertEqual(contract.resume_offset(path,marker,self.asset(),digest),3)
            with self.assertRaises(ValueError):contract.resume_offset(path,{**marker,'state':'quarantine_unverified_response'},self.asset(),digest)
            with self.assertRaises(ValueError):contract.resume_offset(path,{**marker,'asset':{}},self.asset(),digest)
            path.write_bytes(b'abd')
            with self.assertRaises(ValueError):contract.resume_offset(path,marker,self.asset(),digest)

    def test_HDF5_schema_does_not_read_expression_values_or_infer_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'tiny.h5ad'
            with h5py.File(path,'w') as handle:
                handle.create_group('obs');handle.create_group('var');group=handle.create_group('X')
                group.attrs['encoding-type']='csr_matrix';group.attrs['shape']=[2,3]
                group.create_dataset('data',data=np.array([.2,.4]));group.create_dataset('indices',data=[0,1])
            with h5py.File(path,'r') as handle,patch.object(h5py.Dataset,'__getitem__',side_effect=AssertionError('No expression values may be read')):
                result=contract.expression_schema(handle)
            self.assertEqual(result['containers']['X']['shape'],[2,3]);self.assertEqual(result['containers']['X']['data_dtype'],'float64')
            self.assertFalse(result['expression_values_read']);self.assertFalse(result['raw_count_units_confirmed'])

    def test_fixed_author_asset_and_strict_Slurm_source_guards(self):
        plan=json.loads((ROOT/'configs/lineage-external-acquisition-v1.json').read_text())
        sources=json.loads((ROOT/plan['source_protocol']).read_text())
        self.assertEqual(sources['sources'][plan['source']]['assets'][0]['size'],2640664779)
        args=[sys.executable,str(DIRECTORY/'run_acquire.py'),'--storage-root','not-read','--run-id','not-created','--expected-source','not-used']
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        result=subprocess.run(args,env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires Slurm',result.stderr)
        env.update(SLURM_JOB_ID='tiny_guard_only',EMFM_JOB_SOURCE_COMMIT='different')
        result=subprocess.run(args,env=env,capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn('Exact submitted source required',result.stderr)


if __name__=='__main__':unittest.main()
