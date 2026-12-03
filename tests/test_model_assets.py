import copy
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / "scripts" / "download_model_assets.py"
SPEC = importlib.util.spec_from_file_location("emfm_model_assets", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ModelAssetTests(unittest.TestCase):
    def test_manifest_requires_pinned_provenance_and_safe_paths(self):
        revision = "a" * 40
        manifest = {"repository": "publisher/model", "revision": revision, "hash_source": "publisher LFS",
                    "assets": [{"filename": "model.bin", "size": 16, "sha256": "b" * 64,
                                "publisher_url": f"https://publisher.test/{revision}/model.bin",
                                "url": "https://mirror.test/model.bin"}]}
        self.assertEqual(MODULE.validate_manifest(manifest), manifest)
        for field, value in [("filename", "../model.bin"), ("filename", "C:\\model.bin"),
                             ("size", 0), ("sha256", ""), ("publisher_url", "https://publisher.test/main/model.bin"),
                             ("url", "http://mirror.test/model.bin"),
                             ("url", "https://token@mirror.test/model.bin")]:
            altered = copy.deepcopy(manifest)
            altered["assets"][0][field] = value
            with self.assertRaises(ValueError):
                MODULE.validate_manifest(altered)
        altered = copy.deepcopy(manifest)
        altered["hash_source"] = ""
        with self.assertRaises(ValueError):
            MODULE.validate_manifest(altered)


if __name__ == "__main__":
    unittest.main()
