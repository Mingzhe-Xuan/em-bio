import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from emfm.data.download import sha256_file

ROOT=Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def fixture():
    previous=Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        try:
            os.chdir(directory);folder=Path('models/tiny');folder.mkdir(parents=True)
            payload=b'opaque complete publisher model 0123456789';metadata=b'{"tiny":true}'
            weights={'filename':'model.safetensors','size':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}
            config={'filename':'config.json','size':len(metadata),'sha256':hashlib.sha256(metadata).hexdigest()}
            (folder/'config.json').write_bytes(metadata)
            Path('assets.json').write_text(json.dumps({'variant':'Geneformer-V2-316M','assets':[weights,config]}))
            incoming=folder/'model.safetensors.sftp-window-partial';incoming.write_bytes(payload[:9])
            Path('plan.json').write_text(json.dumps({'asset_manifest':'assets.json','model_directory':folder.as_posix(),'incoming_file':incoming.as_posix()}))
            yield folder,incoming,payload,weights
        finally:os.chdir(previous)


class Original316IncomingTests(unittest.TestCase):
    def entry(self):
        spec=importlib.util.spec_from_file_location('original316_incoming',ROOT/'scripts/check_original316_incoming.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

    def invoke(self,module,runid,payload,*,adopt=False,expected_size=None,expected_sha=None,budget_error=False):
        argv=['check','--plan','plan.json','--expected-prefix-size',str(len(payload) if expected_size is None else expected_size),
              '--expected-prefix-sha256',expected_sha or hashlib.sha256(payload).hexdigest(),'--run-id',runid]
        if adopt:argv.append('--adopt')
        def budget(plan,asset,free,*,verified_existing_bytes):
            self.assertEqual(verified_existing_bytes,len(payload))
            if budget_error:raise ValueError('No remaining resource reserve')
            return {'verified_existing_bytes':verified_existing_bytes,'tiny_only_mock':True}
        with patch.dict(os.environ,SLURM_JOB_ID='tiny',EMFM_JOB_SOURCE_COMMIT='a'*40),patch('sys.argv',argv), \
             patch('emfm.data.resource_budget.original316_recovery_budget',side_effect=budget),contextlib.redirect_stdout(io.StringIO()):
            module.main()

    def test_exact_prefix_then_full_adoption_and_idempotent_formal_verification(self):
        module=self.entry()
        with fixture() as (folder,incoming,payload,asset):
            self.invoke(module,'prefix',payload[:9]);out=Path('runs/resource-prefixes/prefix')
            done=json.loads((out/'completed.json').read_text());self.assertFalse(done['full_model_adopted'])
            self.assertTrue(done['prefix']['full_local_prefix_sha256_verified']);self.assertFalse(done['prefix']['full_publisher_sha256_verified'])
            self.assertFalse((folder/'model.safetensors').exists());self.assertEqual(incoming.read_bytes(),payload[:9])
            incoming.write_bytes(payload);self.invoke(module,'adopt',payload,adopt=True)
            formal=folder/'model.safetensors';self.assertEqual(formal.read_bytes(),payload);self.assertFalse(incoming.exists())
            out=Path('runs/resource-adoption/adopt');done=json.loads((out/'completed.json').read_text())
            self.assertTrue(done['model']['full_publisher_sha256_verified']);self.assertTrue(done['full_model_adopted'])
            self.assertEqual(done['config_sha256'],sha256_file(out/'config.json'))
            self.assertEqual(done['artifacts']['verified-prefix.json']['sha256'],sha256_file(out/'verified-prefix.json'))
            self.invoke(module,'already',payload,adopt=True)
            self.assertTrue(json.loads(Path('runs/resource-adoption/already/completed.json').read_text())['already_formal'])

    def test_wrong_prefix_size_sha_metadata_budget_and_early_adoption_never_publish(self):
        module=self.entry()
        for fault in ('size','sha','metadata','budget','early-adopt'):
            with self.subTest(fault=fault),fixture() as (folder,incoming,payload,asset):
                kwargs={};data=payload[:9]
                if fault=='size':kwargs['expected_size']=10
                if fault=='sha':kwargs['expected_sha']='0'*64
                if fault=='metadata':(folder/'config.json').write_bytes(b'wrong metadata')
                if fault=='budget':kwargs['budget_error']=True
                if fault=='early-adopt':kwargs['adopt']=True
                with self.assertRaises(ValueError):self.invoke(module,fault,data,**kwargs)
                self.assertFalse((folder/'model.safetensors').exists());self.assertEqual(incoming.read_bytes(),data)

    def test_unsafe_resource_path_and_existing_other_formal_file_refuse(self):
        module=self.entry()
        with fixture() as (folder,incoming,payload,asset):
            plan=json.loads(Path('plan.json').read_text());original=plan.copy();plan['incoming_file']='../unowned/model.safetensors.sftp-window-partial'
            Path('plan.json').write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'Exact task'):self.invoke(module,'unsafe',payload[:9])
            Path('plan.json').write_text(json.dumps(original));(folder/'model.safetensors').write_bytes(b'previous formal model')
            with self.assertRaises(ValueError):self.invoke(module,'existing',payload[:9])
            self.assertEqual((folder/'model.safetensors').read_bytes(),b'previous formal model')


if __name__=='__main__':unittest.main()
