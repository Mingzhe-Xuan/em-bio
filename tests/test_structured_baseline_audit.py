import copy
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('structured_audit_sources',
    Path(__file__).resolve().parents[1] / 'scripts/structured_baseline_audit/sources.py')
sources = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sources)


class StructuredAuditSourceTests(unittest.TestCase):
    def fixture(self):
        raw = b'author_function <- function(x) x\n'
        revision = 'a' * 40
        item = {'path': 'R/core.R', 'size': len(raw),
                'sha256': hashlib.sha256(raw).hexdigest(),
                'git_blob_sha1': hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest(),
                'source_url': 'https://raw.githubusercontent.com/author/model/' + revision + '/R/core.R'}
        return raw, {'methods': {'example': {'repository': 'author/model', 'revision': revision, 'files': [item]}}}

    def test_original_bytes_verified_and_corruption_rejected(self):
        raw, manifest = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            target, _ = sources.inventory(manifest, folder)[0]
            target.parent.mkdir(parents=True)
            target.write_bytes(raw)
            self.assertEqual(sources.verify(manifest, folder), 1)
            target.write_bytes(raw.replace(b'x', b'y'))
            with self.assertRaisesRegex(ValueError, 'must all match'):
                sources.verify(manifest, folder)

    def test_path_escape_and_nonimmutable_url_rejected(self):
        _, manifest = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            for path in ['../outside.R', '/absolute.R', 'R\\outside.R']:
                bad = copy.deepcopy(manifest)
                bad['methods']['example']['files'][0]['path'] = path
                with self.subTest(path=path), self.assertRaises(ValueError):
                    sources.inventory(bad, folder)
            bad = copy.deepcopy(manifest)
            bad['methods']['example']['files'][0]['source_url'] = 'https://raw.githubusercontent.com/author/model/main/R/core.R'
            with self.assertRaisesRegex(ValueError, 'immutable'):
                sources.inventory(bad, folder)

    def test_branch_name_cannot_substitute_for_pinned_revision(self):
        _, manifest = self.fixture()
        manifest['methods']['example']['revision'] = 'main'
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, 'commit'):
            sources.inventory(manifest, folder)


if __name__ == '__main__':
    unittest.main()
