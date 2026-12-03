import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import unittest
import urllib.error


PATH = Path(__file__).resolve().parents[1] / "scripts" / "probe_fm_resources.py"
SPEC = importlib.util.spec_from_file_location("emfm_resource_probe", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Response(io.BytesIO):
    status = 206
    headers = {"Content-Range": "bytes 0-1023/999999"}

    def geturl(self):
        return "https://example.org/file?private_signed_query=not-for-logs"


class Opener:
    def __init__(self, response):
        self.response = response

    def open(self, request, timeout):
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class ResourceProbeTests(unittest.TestCase):
    def test_body_is_bounded_and_signed_url_is_not_logged(self):
        result = MODULE.probe_resource({"name": "fixture", "url": "https://example.org/file"},
                                       opener=Opener(Response(b"a" * 10000)))
        self.assertEqual(result["sample_bytes"], 1024)
        self.assertEqual(result["final_host"], "example.org")
        self.assertTrue(result["accessible"])
        self.assertNotIn("private_signed_query", str(result))
        error = urllib.error.HTTPError("https://example.org/", 403, "Forbidden", {}, io.BytesIO(b"denied"))
        result = MODULE.probe_resource({"name": "denied", "url": "https://example.org/"},
                                       opener=Opener(error))
        self.assertFalse(result["accessible"])
        self.assertEqual(result["status"], 403)

    def test_cli_help_and_network_guard(self):
        env = dict(os.environ)
        env.pop("SLURM_JOB_ID", None)
        help_result = subprocess.run([sys.executable, str(PATH), "--help"], env=env,
                                     capture_output=True, timeout=15)
        self.assertEqual(help_result.returncode, 0)
        denied = subprocess.run([sys.executable, str(PATH)], env=env,
                                capture_output=True, timeout=15)
        self.assertEqual(denied.returncode, 2)
        self.assertIn(b"through Slurm", denied.stderr)


if __name__ == "__main__":
    unittest.main()
