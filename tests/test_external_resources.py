import os,subprocess,sys
from pathlib import Path
import tempfile
import unittest
from emfm.infrastructure.external_baselines.resources import apt_records,ensure_venv
from emfm.infrastructure.external_baselines.relay import receive


class ExternalResourcesTest(unittest.TestCase):
    def test_vendor_snapshot_parser_and_path_guard(self):
        valid='Package: r-cran-test\nVersion: 1.2-3\nFilename: pool/test_1.2.deb\nSize: 42\nSHA256: '+'a'*64+'\n'
        self.assertEqual(apt_records(valid)[0]['size'],42)
        with self.assertRaises(ValueError):apt_records(valid.replace('pool/test_1.2.deb','../../test.deb'))
        with self.assertRaises(ValueError):apt_records(valid.replace('a'*64,'not-a-hash'))
        self.assertEqual(apt_records('Package: unrelated\n'),[])

    def test_refuses_unrelated_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):ensure_venv(folder,'r')

    def test_fragmented_socks_receive_and_eof(self):
        class Socket:
            def __init__(self):self.blocks=[b'a',b'bc',b'']
            def recv(self,n):return self.blocks.pop(0)
        self.assertEqual(receive(Socket(),3),b'abc')
        with self.assertRaises(ConnectionError):receive(Socket(),4)

    def test_resource_guard_precedes_environment_or_network(self):
        env={k:v for k,v in os.environ.items() if k not in ('SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT')}
        r=subprocess.run([sys.executable,'scripts/external_baselines/resources.py','--kind','r','--storage-root','missing',
                          '--run-id','tiny','--expected-source','fake'],capture_output=True,text=True,env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr);self.assertNotIn('FileNotFoundError',r.stderr)
