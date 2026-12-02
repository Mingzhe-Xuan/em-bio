import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "emfm_bootstrap_selector", Path(__file__).resolve().parents[1] / "scripts/select_bootstrap_wheel.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
select_wheel = module.select_wheel


class BootstrapWheelTests(unittest.TestCase):
    def test_python2_release_order_cannot_select_an_incompatible_wheel(self):
        def wheel(tag):
            return {"filename": f"PySocks-1.7.1-{tag}-none-any.whl", "packagetype": "bdist_wheel",
                    "url": "https://files.pythonhosted.org/test.whl", "digests": {"sha256": "a" * 64}}
        filename, _, _ = select_wheel({"urls": [wheel("py27"), wheel("py3")]})
        self.assertTrue(filename.endswith("-py3-none-any.whl"))
        with self.assertRaisesRegex(ValueError, "No Python 3"):
            select_wheel({"urls": [wheel("py27")]})
