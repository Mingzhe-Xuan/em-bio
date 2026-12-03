import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('model_asset_dns_entry',Path(__file__).resolve().parents[1]/'scripts/download_model_assets.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class ModelAssetDNSTests(unittest.TestCase):
    def setUp(self):
        self.manifest={'assets':[{'url':'https://huggingface.co/repo/revision/model.safetensors'}]}

    def test_default_has_no_cache_and_explicit_public_cache_retains_original_host(self):
        self.assertIsNone(module.validate_dns_cache(None,[],None,self.manifest))
        addresses=['13.35.202.121','13.35.202.34','13.35.202.40','13.35.202.97']
        result=module.validate_dns_cache('huggingface.co',addresses,'fresh lookup recorded at submission',self.manifest)
        self.assertEqual(result['addresses'],addresses);self.assertEqual(result['host'],'huggingface.co')

    def test_incomplete_private_or_foreign_host_cache_refused(self):
        cases=[('huggingface.co',[],None),(None,['13.35.202.121'],'lookup'),
               ('huggingface.co',['127.0.0.1'],'lookup'),('huggingface.co',['10.0.0.1'],'lookup'),
               ('wrong.example',['13.35.202.121'],'lookup'),('huggingface.co','13.35.202.121','lookup')]
        for host,addresses,source in cases:
            with self.subTest(host=host,addresses=addresses),self.assertRaises(ValueError):
                module.validate_dns_cache(host,addresses,source,self.manifest)

    def test_explicit_proxy_transport_refuses_combined_dns_mode(self):
        self.assertIsNone(module.validate_transport('direct',None))
        self.assertEqual(module.validate_transport('loopback-socks',None),'socks5h://127.0.0.1:1080')
        with self.assertRaises(ValueError):module.validate_transport('loopback-socks',{'host':'huggingface.co'})

    def test_proxy_health_failure_blocks_all_asset_writes(self):
        manifest=Path(__file__).resolve().parents[1]/'configs/geneformer-v2-316m-assets.json'
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                with patch.dict(os.environ,{'SLURM_JOB_ID':'fixture'}), \
                        patch('sys.argv',['download','--manifest',str(manifest),'--output','models/fixture','--transport','loopback-socks']), \
                        patch.object(module,'probe_loopback_proxy',side_effect=RuntimeError('health failed')), \
                        patch.object(module,'download_file') as download:
                    with self.assertRaisesRegex(RuntimeError,'health failed'):module.main()
                    download.assert_not_called();self.assertFalse(Path('models/fixture').exists())
            finally:os.chdir(previous)
