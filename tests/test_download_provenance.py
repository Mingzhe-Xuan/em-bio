from contextlib import contextmanager, redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class DownloadProvenanceTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / 'scripts/download_validation_data.py'
        spec = importlib.util.spec_from_file_location('download_validation_fixture', source)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    @contextmanager
    def fixture(self, wrapper_commit=None):
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                Path('logs').mkdir()
                manifest = {'datasets': {'tiny': {'record': '123', 'filename': 'tiny.h5ad',
                    'url': 'https://zenodo.org/records/123/files/tiny.h5ad',
                    'metadata_url': 'https://zenodo.org/api/records/123',
                    'size': 4, 'publisher_md5': hashlib.md5(b'data').hexdigest()}}}
                Path('manifest.json').write_text(json.dumps(manifest))
                with patch.dict(os.environ, {'SLURM_JOB_ID': 'fixture'}):
                    os.environ.pop('EMFM_JOB_SOURCE_COMMIT', None)
                    if wrapper_commit:
                        os.environ['EMFM_JOB_SOURCE_COMMIT'] = wrapper_commit
                    with patch('sys.argv', ['download', '--dataset', 'tiny', '--manifest', 'manifest.json']), redirect_stdout(io.StringIO()):
                        yield Path('data/external-validation/tiny/tiny.h5ad')
            finally:
                os.chdir(original)

    def test_start_or_wrapper_commit_survives_repository_head_change_during_download(self):
        for wrapper in (None, 'c' * 40):
            with self.subTest(wrapper=wrapper), self.fixture(wrapper) as path:
                head = {'value': 'a' * 40}
                def download(*args, **kwargs):
                    path.parent.mkdir(parents=True)
                    path.write_bytes(b'data')
                    head['value'] = 'b' * 40
                with patch.object(self.module.subprocess, 'check_output', side_effect=lambda *a, **k: head['value'] + '\n') as git:
                    with patch('emfm.data.download.download_file', side_effect=download):
                        self.module.main()
                result = json.loads(Path('logs/validation-data-fixture.json').read_text())
                self.assertEqual(result['commit'], wrapper or 'a' * 40)
                self.assertEqual(result['provenance_version'], 2)
                self.assertFalse(result['existing_complete_file_revalidated'])
                self.assertEqual(git.call_count, 0 if wrapper else 1)

    def test_preexisting_matching_file_is_explicitly_revalidated_without_network(self):
        with self.fixture('c' * 40) as path:
            path.parent.mkdir(parents=True)
            path.write_bytes(b'data')
            with patch('emfm.data.download.subprocess.run', side_effect=AssertionError('Network forbidden for fixture')):
                self.module.main()
            result = json.loads(Path('logs/validation-data-fixture.json').read_text())
            self.assertTrue(result['existing_complete_file_revalidated'])
            self.assertEqual(result['observed_sha256_not_publisher_signature'], hashlib.sha256(b'data').hexdigest())

    def test_preexisting_equal_size_bad_file_is_not_revalidated_or_overwritten(self):
        with self.fixture('c' * 40) as path:
            path.parent.mkdir(parents=True)
            path.write_bytes(b'bad!')
            with patch('emfm.data.download.subprocess.run', side_effect=AssertionError('Network forbidden for fixture')):
                with self.assertRaisesRegex(ValueError, 'failed validation'):
                    self.module.main()
            self.assertEqual(path.read_bytes(), b'bad!')
            self.assertFalse(Path('logs/validation-data-fixture.json').exists())

    def test_task_dns_cache_is_logged_with_explicit_source_for_registered_transport(self):
        with self.fixture('c' * 40) as path:
            manifest = json.loads(Path('manifest.json').read_text())
            manifest['datasets']['tiny']['transport_urls'] = {
                'scverse': 'https://exampledata.scverse.org/pertpy/tiny.h5ad'}
            Path('manifest.json').write_text(json.dumps(manifest))
            path.parent.mkdir(parents=True)
            path.write_bytes(b'data')
            with patch('sys.argv', ['download', '--dataset', 'tiny', '--manifest', 'manifest.json',
                    '--transport', 'scverse', '--resolve-address', '104.21.61.133',
                    '--resolve-source', 'fixture public DNS lookup']):
                self.module.main()
            result = json.loads(Path('logs/validation-data-fixture.json').read_text())
            self.assertEqual(result['task_dns_cache']['addresses'], ['104.21.61.133'])
            self.assertEqual(result['task_dns_cache']['lookup_source'], 'fixture public DNS lookup')
            self.assertTrue(result['publisher_full_file_checksum_verified'])

    def test_dns_override_without_source_or_transport_is_refused_before_download(self):
        with self.fixture('c' * 40):
            for extra in [ ['--transport', 'scverse', '--resolve-address', '104.21.61.133'],
                           ['--resolve-address', '104.21.61.133', '--resolve-source', 'fixture'],
                           ['--transport', 'scverse', '--resolve-address', '127.0.0.1', '--resolve-source', 'fixture'] ]:
                with self.subTest(extra=extra), patch('sys.argv',
                        ['download', '--dataset', 'tiny', '--manifest', 'manifest.json'] + extra):
                    with patch('emfm.data.download.download_file', side_effect=AssertionError('Download forbidden')):
                        with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit) as error:
                            self.module.main()
                        self.assertEqual(error.exception.code, 2)
