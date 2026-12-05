import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
import types

from emfm.data.resource_http import download_missing_parts
from emfm.data.resource_parts import assemble_checked_parts


class ResourceHTTPTests(unittest.TestCase):
    def fixture(self,root):
        payload=b'canonical-publisher-resource-bytes-0123456789'*3
        asset={'filename':'model.safetensors','size':len(payload),'sha256':hashlib.sha256(payload).hexdigest(),
            'publisher_url':'https://example.test/pinned/model.safetensors'}
        parts=[{'index':i,'offset':off,'size':len(payload[off:off+9]),'sha256':hashlib.sha256(payload[off:off+9]).hexdigest()}
            for i,off in enumerate(range(0,len(payload),9))]
        plan={'source_asset':asset,'chunk_bytes':9,'parts':parts};(root/'manifest.json').write_text(json.dumps(plan))
        (root/'part-00000.bin').write_bytes(payload[:9]);(root/'part-00001.bin.sftp-partial').write_bytes(payload[9:18])
        (root/'part-00002.bin.sftp-partial').write_bytes(payload[18:21])
        return asset,plan,payload

    def test_all_parts_tail_concurrency_prefix_preservation_and_full_publisher_assembly(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);asset,plan,payload=self.fixture(root);calls=[];lock=threading.Lock();active=0;peak=0
            def fetch(url,start,end,total):
                nonlocal active,peak
                self.assertEqual((url,total),(asset['publisher_url'],asset['size']))
                with lock:active+=1;peak=max(peak,active);calls.append((start,end))
                time.sleep(.01)
                with lock:active-=1
                return payload[start:end+1]
            result=download_missing_parts(root,asset,fetch,workers=4,progress=lambda s:None)
            self.assertEqual(result['existing_indices'],[0]);self.assertEqual(result['promoted_indices'],[1]);self.assertLessEqual(peak,4)
            self.assertGreater(peak,1);self.assertEqual(calls[-1][1],len(payload)-1)
            self.assertEqual((root/'part-00002.bin.sftp-partial').read_bytes(),payload[18:21])
            self.assertEqual((root/'part-00001.bin.sftp-partial').read_bytes(),payload[9:18])
            assembled=assemble_checked_parts(root,root/'formal/model.safetensors',asset)
            self.assertTrue(assembled['full_publisher_sha256_verified']);self.assertEqual((root/'formal/model.safetensors').read_bytes(),payload)
            download_missing_parts(root,asset,lambda *a:(_ for _ in ()).throw(AssertionError('Already complete')),progress=lambda s:None)

    def test_bad_existing_plan_or_prefix_refuses_before_any_fetch(self):
        for fault in ('corrupt','prefix','plan','workers','publisher'):
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);asset,plan,payload=self.fixture(root);workers=4
                if fault=='corrupt':(root/'part-00000.bin').write_bytes(b'corrupt')
                elif fault=='prefix':(root/'part-00001.bin.sftp-partial').write_bytes(b'corrupted')
                elif fault=='plan':plan['parts'][2]['offset']+=1;(root/'manifest.json').write_text(json.dumps(plan))
                elif fault=='workers':workers=5
                else:asset={**asset,'sha256':'a'*64}
                with self.assertRaises(ValueError,msg=fault):download_missing_parts(root,asset,lambda *a:(_ for _ in ()).throw(AssertionError('Must not fetch')),workers=workers)

    def test_failed_wave_does_not_continue_or_publish_bad_range(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);asset,plan,payload=self.fixture(root);calls=[]
            def fetch(url,start,end,total):calls.append(start);return b'incorrect'
            with self.assertRaisesRegex(ValueError,'canonical part'):download_missing_parts(root,asset,fetch,workers=4,progress=lambda s:None)
            self.assertEqual(len(calls),4);self.assertFalse((root/'part-00002.bin').exists());self.assertFalse(list(root.glob('.http-part-*')))

    def test_tiny_slurm_entry_enforces_proxy_deadline_and_keeps_whole_adoption_separate(self):
        path=Path(__file__).resolve().parents[1]/'scripts/recover_cancer_parts_http.py'
        spec=importlib.util.spec_from_file_location('tiny_http_recovery',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                Path('parts').mkdir();asset,plan,payload=self.fixture(Path('parts'));Path('configs').mkdir()
                Path('assets.json').write_text(json.dumps({'assets':[asset]}))
                Path('configs/geneformer-cancer-recovery-v1.json').write_text(json.dumps({'asset_manifest':'assets.json','parts_directory':'parts'}))
                def fetch(url,start,end,total,**kwargs):
                    self.assertEqual(kwargs,{'proxy_url':'socks5h://127.0.0.1:1080','max_time':40,'retries':0,'limit_rate':'256K'})
                    return payload[start:end+1]
                probe=types.SimpleNamespace(probe_loopback_proxy=lambda proxy:{'http_status':'200','proxy':proxy})
                with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'a'*40}), \
                        patch.dict('sys.modules',{'download_model_assets':probe}), \
                        patch('emfm.data.resource_budget.cancer_recovery_budget',return_value={'bounded':True}), \
                        patch('emfm.data.download.curl_chunk',side_effect=fetch), \
                        patch('sys.argv',['recover','--run-id','tiny']),redirect_stdout(io.StringIO()):
                    module.main()
                done=json.loads(Path('runs/resource-staging/tiny/completed.json').read_text())
                self.assertTrue(done['all_part_hashes_verified']);self.assertFalse(done['full_model_adopted'])
                self.assertEqual(done['workers'],1);self.assertEqual(done['request_retries'],0)
                self.assertEqual(done['per_request_rate_limit'],'256K')
            finally:os.chdir(previous)


if __name__=='__main__':unittest.main()
