import os
import subprocess
import sys
import unittest
from pathlib import Path


class BenchmarkCliTests(unittest.TestCase):
    def test_default_refuses_real_data_run_before_file_access_without_slurm(self):
        root = Path(__file__).resolve().parents[1]
        environment = dict(os.environ)
        environment.pop("SLURM_JOB_ID", None)
        result = subprocess.run([sys.executable, str(root / "scripts/benchmark_sciplex2.py"),
                                 "--data", "definitely-does-not-exist.h5ad"], cwd=root,
                                env=environment, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("must run through the Slurm entry point", result.stderr)
        self.assertNotIn("FileNotFoundError", result.stderr)

    def test_help_is_available_without_executing_a_benchmark(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, str(root / "scripts/benchmark_sciplex2.py"), "--help"],
                                cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0)
        self.assertIn("--allow-local-development", result.stdout)
