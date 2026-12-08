import hashlib
import importlib.util
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class NativeRecoveryTests(unittest.TestCase):
    def test_native_transfer_never_starts_relay_and_requires_full_publisher_hash(self):
        entry = Path('scripts/external_baselines/recover_payloads.py').absolute()
        spec = importlib.util.spec_from_file_location('native_resource_recovery', entry)
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as directory:
                root=Path(directory);store=root/'cache/external-baselines/payloads';store.mkdir(parents=True)
                output=root/'run';output.mkdir()
                payload=b'01234567';digest=hashlib.sha256(payload).hexdigest()
                inventory={'publisher_hashes_verified':True,'files':{'x.bin':{
                    'size':8,'sha256':digest,'publisher_url':'https://example.test/publisher'}}}
                path=root/'inventory.json';path.write_text(json.dumps(inventory))
                # An interrupted SFTP prefix is preserved; only the remaining range is fetched.
                prefix=store/'x.bin.sftp-partial';prefix.write_bytes(payload[:3])
                def fetch(url,start,end,total,**kwargs):
                    self.assertEqual((start,end,total),(3,7,8))
                    self.assertEqual(kwargs,{'max_time':30,'retries':0,'native_proxy_chain':True})
                    return b'wrong' if corrupt else payload[start:end+1]
                args=['recover','--inventory',str(path),'--inventory-sha256',hashlib.sha256(path.read_bytes()).hexdigest(),
                      '--resource-root',str(store),'--storage-root',str(root),'--expected-source','a'*40,
                      '--run-id','tiny','--native-proxy-chain']
                with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'a'*40}), \
                     patch('sys.argv',args), \
                     patch('emfm.infrastructure.persistent_workspace.persistent_task_output',return_value=(output,{})), \
                     patch('emfm.infrastructure.external_baselines.resources.network_health',return_value={'http_status':'200'}), \
                     patch('emfm.infrastructure.external_baselines.relay.http_relay',side_effect=AssertionError('No relay on native route')), \
                     patch('emfm.data.download.curl_chunk',side_effect=fetch),redirect_stdout(io.StringIO()):
                    if corrupt:
                        with self.assertRaisesRegex(ValueError,'publisher SHA'):module.main()
                        self.assertFalse((store/'x.bin').exists())
                        self.assertFalse((store/'resource-manifest.json').exists())
                    else:
                        module.main()
                        self.assertEqual((store/'x.bin').read_bytes(),payload)
                        self.assertEqual((store/'resource-manifest.json').read_bytes(),path.read_bytes())
                        done=json.loads((output/'completed.json').read_text())
                        self.assertTrue(done['resource_store_complete'])
                        self.assertTrue(done['native_proxy_chain'])
                        self.assertEqual(done['network_bytes'],5)
                self.assertEqual(prefix.read_bytes(),payload[:3])


if __name__=='__main__':unittest.main()
