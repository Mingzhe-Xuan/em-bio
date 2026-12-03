import importlib.util
from pathlib import Path
import unittest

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
