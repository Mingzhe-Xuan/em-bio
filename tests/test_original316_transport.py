from contextlib import contextmanager, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

REPO=Path(__file__).resolve().parents[1]


class Original316TransportTests(unittest.TestCase):
    def exercise(self,transport=None,healthy=True):
        spec=importlib.util.spec_from_file_location('test_original316_download',REPO/'scripts/external_baselines/download_316m.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/'output';output.mkdir();previous=Path.cwd()
            @contextmanager
            def relay():yield 'http://127.0.0.1:32100'
            health=Mock(return_value={'compute_node_path_verified':True})
            if not healthy:health.side_effect=RuntimeError('actual compute-node path unavailable')
            downloads=[]
            def download(url,path,size,sha,**kwargs):
                downloads.append(dict(url=url,size=size,sha256=sha,**kwargs))
                path.write_bytes(b'opaque fixture')
            args=['download','--storage-root',str(root),'--expected-source','a'*40,'--run-id','tiny']
            if transport:args+=['--transport',transport]
            try:
                os.chdir(root)
                with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'a'*40}),\
                     patch('sys.argv',args),redirect_stdout(io.StringIO()),\
                     patch('emfm.infrastructure.persistent_workspace.persistent_task_output',return_value=(output,{})),\
                     patch('emfm.infrastructure.external_baselines.resources.network_health',health),\
                     patch('emfm.infrastructure.external_baselines.relay.http_relay',side_effect=relay) as relay_mock,\
                     patch('emfm.data.download.download_file',side_effect=download):
                    if healthy:module.main()
                    else:
                        with self.assertRaisesRegex(RuntimeError,'compute-node'):module.main()
                if not healthy:
                    self.assertFalse(downloads);self.assertFalse((output/'completed.json').exists())
                    return
                done=json.loads((output/'completed.json').read_text())
                expected=json.loads((REPO/'configs/geneformer-v2-316m-assets.json').read_text())
                self.assertEqual(len(downloads),len(expected['assets']))
                for actual,asset in zip(downloads,expected['assets']):
                    self.assertEqual((actual['url'],actual['size'],actual['sha256']),
                                     (asset['url'],asset['size'],asset['sha256']))
                if transport=='direct-socks':
                    health.assert_called_once_with(direct_socks=True);relay_mock.assert_not_called()
                    self.assertTrue(all(r['fetch'].keywords['proxy_url']=='socks5h://127.0.0.1:1080'
                                        and r['fetch'].keywords['http1_only'] is True for r in downloads))
                else:
                    health.assert_called_once_with();relay_mock.assert_called_once_with()
                    self.assertTrue(all('proxy_url' not in r['fetch'].keywords for r in downloads))
                self.assertEqual(done['transport'],transport or 'http-relay')
            finally:os.chdir(previous)

    def test_direct_socks_keeps_exact_publisher_assets_and_never_calls_relay(self):
        self.exercise('direct-socks')

    def test_default_transport_preserves_legacy_relay(self):
        self.exercise()

    def test_failed_compute_health_prevents_download_and_completion(self):
        self.exercise('direct-socks',healthy=False)

    def test_slurm_and_exact_source_guards_precede_network_and_paths(self):
        env={**os.environ,'PYTHONPATH':'src'};env.pop('SLURM_JOB_ID',None)
        args=[sys.executable,str(REPO/'scripts/external_baselines/download_316m.py'),
              '--storage-root','missing','--expected-source','a'*40,'--run-id','tiny','--transport','direct-socks']
        for wrong_source in (False,True):
            if wrong_source:env.update(SLURM_JOB_ID='tiny',EMFM_JOB_SOURCE_COMMIT='b'*40)
            result=subprocess.run(args,env=env,capture_output=True,encoding='utf-8',timeout=20)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Slurm and exact source',result.stderr)
            self.assertNotIn('FileNotFoundError',result.stderr)


if __name__=='__main__':unittest.main()
