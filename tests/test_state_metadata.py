import tempfile
import unittest
from pathlib import Path
import zipfile

import numpy as np


class UnrelatedMetadata:
    pass


class StateMetadataTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional Torch runtime is required")
        self.torch = torch

    def test_numpy_string_keys_with_both_scalar_module_paths(self):
        from emfm.adapters.state_metadata import load_condition_map

        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / "original.pt"
            self.torch.save({np.str_("drug_1"): self.torch.tensor([0., 1.])}, original)
            for core in (b"numpy.core", b"numpy._core"):
                with self.subTest(core=core):
                    path = Path(directory) / (core.decode() + ".pt")
                    with zipfile.ZipFile(original) as reader, zipfile.ZipFile(path, "w") as writer:
                        for member in reader.infolist():
                            data = reader.read(member.filename)
                            if member.filename.endswith("/data.pkl"):
                                data = data.replace(b"numpy._core.multiarray", b"numpy.core.multiarray")
                                data = data.replace(b"numpy.core.multiarray", core + b".multiarray")
                            writer.writestr(member, data)
                    before = list(self.torch.serialization.get_safe_globals())
                    result = load_condition_map(path)
                    self.assertEqual(type(next(iter(result))), str)
                    self.assertTrue(self.torch.equal(result["drug_1"], self.torch.tensor([0., 1.])))
                    self.assertEqual(self.torch.serialization.get_safe_globals(), before)

    def test_unrelated_global_rejected_before_loading(self):
        from emfm.adapters.state_metadata import load_condition_map

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.pt"
            self.torch.save({"drug": UnrelatedMetadata()}, path)
            with self.assertRaisesRegex(ValueError, "Unexpected globals"):
                load_condition_map(path)

    def test_non_string_key_or_non_tensor_value_rejected(self):
        from emfm.adapters.state_metadata import load_condition_map

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            for mapping in ({1: self.torch.ones(2)}, {"drug": [0, 1]}, {}):
                self.torch.save(mapping, path)
                with self.assertRaises(ValueError):
                    load_condition_map(path)
