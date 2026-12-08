from copy import deepcopy
import unittest
from emfm.infrastructure.external_baselines.publisher_mirrors import UBUNTU_MIRRORS,resource_request_url


class PublisherMirrorTests(unittest.TestCase):
    def test_default_publisher_url_exactly_unchanged(self):
        for url in ['https://archive.ubuntu.com/ubuntu/pool/universe/r/rmatrix/a.deb','https://cran.r-project.org/src/contrib/a.tar.gz']:
            self.assertEqual(resource_request_url(url),url)

    def test_approved_mirrors_change_only_transport_base_not_artifact_identity(self):
        item={'publisher_url':'https://archive.ubuntu.com/ubuntu/pool/universe/r/rmatrix/r-cran-matrix_1.4-0-1_amd64.deb',
              'sha256':'a'*64,'size':4305254,'version':'1.4-0-1'};original=deepcopy(item)
        for mirror in UBUNTU_MIRRORS:
            self.assertEqual(resource_request_url(item['publisher_url'],mirror),mirror+'pool/universe/r/rmatrix/r-cran-matrix_1.4-0-1_amd64.deb')
        self.assertEqual(item,original)
        self.assertEqual(resource_request_url('https://security.ubuntu.com/ubuntu/pool/restricted/a.deb',UBUNTU_MIRRORS[0]),
                         UBUNTU_MIRRORS[0]+'pool/restricted/a.deb')

    def test_other_publishers_are_never_reinterpreted_as_ubuntu_artifacts(self):
        for url in ['https://cran.r-project.org/src/contrib/pkg.tar.gz','https://archive.ubuntu.com.evil/ubuntu/pool/a.deb']:
            self.assertEqual(resource_request_url(url,UBUNTU_MIRRORS[0]),url)

    def test_unapproved_mirror_and_unsafe_suffix_refused(self):
        url='https://archive.ubuntu.com/ubuntu/pool/a.deb'
        for mirror in ['http://mirrors.ustc.edu.cn/ubuntu/','https://user:pass@mirrors.ustc.edu.cn/ubuntu/',
                       'https://mirrors.ustc.edu.cn/ubuntu','https://example.org/ubuntu/']:
            with self.assertRaisesRegex(ValueError,'approved Ubuntu'):resource_request_url(url,mirror)
        for suffix in ['pool/../../a','pool/%2e%2e/a','pool/a?x=1','pool/a#x','pool/a\\b','dists/jammy/Release']:
            with self.assertRaisesRegex(ValueError,'safe original'):resource_request_url('https://archive.ubuntu.com/ubuntu/'+suffix,UBUNTU_MIRRORS[0])

    def test_optional_mirror_controller_preserves_canonical_manifest_and_full_sha_gate(self):
        import importlib.util,io,json,os,hashlib,tempfile
        from contextlib import redirect_stdout
        from pathlib import Path
        from unittest.mock import patch
        script=Path('scripts/external_baselines/recover_payloads.py').absolute()
        spec=importlib.util.spec_from_file_location('tiny_mirror_recovery',script);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for corrupt,http1 in [(c,h) for c in [False,True] for h in [False,True]]:
            with self.subTest(corrupt=corrupt,http1=http1),tempfile.TemporaryDirectory() as d:
                root=Path(d);store=root/'cache/external-baselines/r';store.mkdir(parents=True);output=root/'output';output.mkdir()
                payload=b'01234567';sha=hashlib.sha256(payload).hexdigest()
                manifest={'publisher_hashes_verified':True,'files':{'a.deb':{'size':8,'sha256':sha,
                    'publisher_url':'https://archive.ubuntu.com/ubuntu/pool/universe/r/a.deb'}}}
                path=root/'inventory.json';path.write_text(json.dumps(manifest));original=path.read_bytes()
                prefix=store/'a.deb.sftp-partial';prefix.write_bytes(payload[:3])
                def fetch(url,start,end,total,**kwargs):
                    self.assertEqual(url,UBUNTU_MIRRORS[0]+'pool/universe/r/a.deb');self.assertEqual((start,end,total),(3,7,8))
                    self.assertEqual(kwargs['proxy_url'],'socks5h://127.0.0.1:1080')
                    self.assertEqual(kwargs.get('http1_only',False),http1)
                    return b'wrong' if corrupt else payload[start:end+1]
                argv=['recover','--inventory',str(path),'--inventory-sha256',hashlib.sha256(original).hexdigest(),
                    '--resource-root',str(store),'--storage-root',str(root),'--expected-source','a'*40,'--run-id','tiny',
                    '--direct-socks','--ubuntu-mirror',UBUNTU_MIRRORS[0]]
                if http1:argv.append('--http1-only')
                with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'a'*40}),patch('sys.argv',argv),\
                     patch('emfm.infrastructure.persistent_workspace.persistent_task_output',return_value=(output,{})),\
                     patch('emfm.infrastructure.external_baselines.resources.network_health',return_value={'http_status':'200'}),\
                     patch('emfm.infrastructure.external_baselines.relay.http_relay',side_effect=AssertionError('No relay on direct route')),\
                     patch('emfm.data.download.curl_chunk',side_effect=fetch),redirect_stdout(io.StringIO()):
                    if corrupt:
                        with self.assertRaisesRegex(ValueError,'publisher SHA'):module.main()
                        self.assertFalse((store/'a.deb').exists());self.assertFalse((store/'resource-manifest.json').exists())
                    else:
                        module.main();self.assertEqual((store/'a.deb').read_bytes(),payload)
                        self.assertEqual((store/'resource-manifest.json').read_bytes(),original)
                        self.assertEqual(json.loads((output/'completed.json').read_text())['ubuntu_mirror'],UBUNTU_MIRRORS[0])
                        self.assertEqual(json.loads((output/'completed.json').read_text()).get('http1_only',False),http1)
                self.assertEqual(prefix.read_bytes(),payload[:3]);self.assertEqual(path.read_bytes(),original)


if __name__=='__main__':unittest.main()
