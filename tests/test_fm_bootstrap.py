import hashlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile


PATH = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_fm_python.py"
SPEC = importlib.util.spec_from_file_location("emfm_fm_bootstrap", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FMBootstrapTests(unittest.TestCase):
    def test_only_a_validated_unique_elf_is_written(self):
        for names, payload, valid in [(["uv.data/scripts/uv"], b"\x7fELFfixture", True),
                                       (["one/uv", "two/uv"], b"\x7fELFfixture", False),
                                       (["uv/uv"], b"not ELF", False)]:
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as z:
                for name in names:
                    z.writestr(name, payload)
            data = buffer.getvalue()
            with tempfile.TemporaryDirectory() as directory:
                wheel = Path(directory) / "uv.whl"
                output = Path(directory) / "tool" / "uv"
                wheel.write_bytes(data)
                digest = hashlib.sha256(data).hexdigest()
                with self.assertRaises(ValueError):
                    MODULE.extract_uv(wheel, output, "0" * 64, len(data))
                self.assertFalse(output.exists())
                if valid:
                    MODULE.extract_uv(wheel, output, digest, len(data))
                    self.assertEqual(output.read_bytes(), payload)
                else:
                    with self.assertRaises(ValueError):
                        MODULE.extract_uv(wheel, output, digest, len(data))
                    self.assertFalse(output.exists())

    def test_network_bootstrap_refuses_without_slurm(self):
        env = dict(os.environ)
        env.pop("SLURM_JOB_ID", None)
        result = subprocess.run([sys.executable, str(PATH)], env=env, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"through Slurm", result.stderr)


if __name__ == "__main__":
    unittest.main()
