import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from emfm.data.verified_range import VerifiedRangeReader, validate_manifest


def fixture(payload, part=7):
    manifest = {'schema_version': 1, 'asset': {'size': len(payload), 'url': 'https://author.invalid/data', 'etag': '"fixture"'},
                'full_source_sha256': hashlib.sha256(payload).hexdigest(), 'part_size': part,
                'part_sha256': [hashlib.sha256(payload[i:i + part]).hexdigest() for i in range(0, len(payload), part)]}
    encoded = json.dumps(manifest).encode()
    return manifest, encoded, hashlib.sha256(encoded).hexdigest()


class VerifiedRangeTests(unittest.TestCase):
    def test_optional_additional_columns_are_literal_bounded_and_keep_default(self):
        from emfm.data.verified_range.schema import requested_obs_columns
        self.assertEqual(requested_obs_columns(['clone', 'time']), ['clone', 'time'])
        self.assertEqual(requested_obs_columns(['clone', 'time'], ['clone', 'well']), ['clone', 'time', 'well'])
        for additional in (['../X'], [''], [None], [str(i) for i in range(33)], 'clone_id'):
            with self.assertRaises(ValueError):
                requested_obs_columns(['clone'], additional)

    def test_required_schema_never_enumerates_groups_or_accesses_expression(self):
        from emfm.data.verified_range.schema import required_obs_schema
        class Node:
            attrs = {'encoding-type': b'array'}
            dtype = 'int64'
            shape = (3,)
        class OnlyObs:
            def __getitem__(self, key):
                if key != 'obs':
                    raise AssertionError('Unrelated root or expression access')
                return {'time': Node()}
            def __iter__(self):
                raise AssertionError('Root enumeration forbidden')
        value = required_obs_schema(OnlyObs(), ['time'])
        self.assertEqual(value['nodes']['time']['shape'], [3])
        self.assertFalse(value['expression_structure_inspected'])
        self.assertFalse(value['raw_count_units_confirmed'])
        with self.assertRaisesRegex(ValueError, 'missing'):
            required_obs_schema(OnlyObs(), ['absent'])
        class Category(dict):
            attrs = {'encoding-type': 'categorical'}
        category = Category(codes=Node(), categories=Node())
        value = required_obs_schema({'obs': {'kind': category}}, ['kind'])
        self.assertEqual(value['nodes']['kind']['codes']['shape'], [3])
        for names in ([], ['time', 'time'], ['../X'], ['']):
            with self.assertRaises(ValueError):
                required_obs_schema(OnlyObs(), names)

    def test_required_scope_is_separate_from_unchanged_original_protocol(self):
        root = Path(__file__).resolve().parents[1]
        old = json.loads((root / 'configs/lineage-remote-metadata-v1.json').read_text())
        new = json.loads((root / 'configs/lineage-remote-required-metadata-v1.json').read_text())
        self.assertEqual(old.get('schema_scope', 'full_structural'), 'full_structural')
        self.assertEqual(new['schema_scope'], 'required_obs_only')
        for key in ('source_protocol', 'source', 'full_source_sha256', 'part_size', 'max_new_bytes', 'range_retries'):
            self.assertEqual(new[key], old[key])

    def test_manifest_requires_exact_identity_and_all_part_hashes(self):
        value, encoded, sha = fixture(b'opaque-fixture')
        self.assertEqual(validate_manifest(encoded, sha, value['asset'], value['full_source_sha256']), value)
        for digest, asset, full in [('0' * 64, value['asset'], value['full_source_sha256']),
                                     (sha, {'size': 1}, value['full_source_sha256']), (sha, value['asset'], '1' * 64)]:
            with self.assertRaises(ValueError):
                validate_manifest(encoded, digest, asset, full)
        for change in [{'part_size': True}, {'part_sha256': []}, {'part_sha256': ['x'] * 2}]:
            altered = json.dumps({**value, **change}).encode()
            with self.assertRaises(ValueError):
                validate_manifest(altered, hashlib.sha256(altered).hexdigest(), value['asset'], value['full_source_sha256'])

    def test_cross_part_seek_readinto_and_EOF_match_bytesio(self):
        data = bytes(range(79))
        manifest, _, _ = fixture(data)
        calls = []
        def fetch(start, end, total):
            calls.append((start, end, total))
            return data[start:end + 1]
        with tempfile.TemporaryDirectory() as directory, VerifiedRangeReader(manifest, directory, fetch, max_new_bytes=79) as reader:
            reference = io.BytesIO(data)
            for offset, whence, size in [(3, 0, 24), (-7, 1, 3), (-9, 2, 20), (100, 0, 7), (0, 0, 79)]:
                self.assertEqual(reader.seek(offset, whence), reference.seek(offset, whence))
                self.assertEqual(reader.read(size), reference.read(size))
            reader.seek(5)
            target = bytearray(19)
            self.assertEqual(reader.readinto(target), 19)
            self.assertEqual(target, data[5:24])
            self.assertEqual(reader.receipt()['network_bytes'], 79)
            self.assertEqual(len(calls), len(manifest['part_sha256']))
            self.assertFalse(reader.receipt()['complete_target_file_adopted'])
            with self.assertRaises(ValueError):
                reader.seek(-1)

    def test_verified_disk_cache_reused_without_network_and_corruption_refused(self):
        data = b'cache-integrity-fixture'
        manifest, _, _ = fixture(data)
        with tempfile.TemporaryDirectory() as directory:
            with VerifiedRangeReader(manifest, directory, lambda s, e, t: data[s:e+1], max_new_bytes=100) as reader:
                self.assertEqual(reader.read(), data)
            def no_fetch(*args):
                self.fail('Cache hit must not use network')
            with VerifiedRangeReader(manifest, directory, no_fetch, max_new_bytes=0) as reader:
                self.assertEqual(reader.read(), data)
            first = Path(directory) / '00000000.part'
            first.write_bytes(b'X' * 7)
            with VerifiedRangeReader(manifest, directory, no_fetch, max_new_bytes=0) as reader:
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    reader.read(1)
            self.assertEqual(first.read_bytes(), b'X' * 7)

    def test_truncated_or_changed_response_never_cached(self):
        manifest, _, _ = fixture(b'1234567890')
        for bad in (b'123456', b'7654321', b'12345678'):
            with tempfile.TemporaryDirectory() as directory, VerifiedRangeReader(manifest, directory, lambda *a: bad, max_new_bytes=100) as reader:
                with self.assertRaises(ValueError):
                    reader.read(1)
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_explicit_network_budget_stops_before_next_fetch(self):
        manifest, _, _ = fixture(b'1234567890')
        calls = []
        def fetch(s, e, total):
            calls.append((s, e))
            return b'1234567890'[s:e+1]
        with tempfile.TemporaryDirectory() as directory, VerifiedRangeReader(manifest, directory, fetch, max_new_bytes=7) as reader:
            self.assertEqual(reader.read(7), b'1234567')
            with self.assertRaisesRegex(RuntimeError, 'budget'):
                reader.read(1)
            self.assertEqual(calls, [(0, 6)])

    def test_tiny_hdf5_file_object_integration_reads_only_named_obs(self):
        import h5py
        import numpy as np
        buffer = io.BytesIO()
        with h5py.File(buffer, 'w') as handle:
            handle.create_group('obs').create_dataset('time', data=[0, 2, 4])
            handle.create_dataset('X', data=np.eye(3))
        data = buffer.getvalue()
        manifest, _, _ = fixture(data, part=128)
        with tempfile.TemporaryDirectory() as directory, VerifiedRangeReader(manifest, directory, lambda s, e, t: data[s:e+1], max_new_bytes=len(data)) as reader:
            with h5py.File(reader, 'r') as handle:
                np.testing.assert_array_equal(handle['obs']['time'][()], [0, 2, 4])
                self.assertEqual(handle['X'].shape, (3, 3))
            self.assertGreater(reader.receipt()['network_requests'], 0)

    def test_remote_audit_is_optional_and_rejects_actual_access_without_Slurm(self):
        root = Path(__file__).resolve().parents[1]
        plan = json.loads((root / 'configs/lineage-remote-metadata-v1.json').read_text())
        self.assertEqual(plan['range_retries'], 0)
        env = dict(os.environ)
        env.pop('SLURM_JOB_ID', None)
        env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        result = subprocess.run([sys.executable, str(root / 'scripts/lineage_remote_metadata/run_audit.py'),
                                 '--manifest', 'not-read', '--manifest-sha256', 'unused', '--storage-root', 'not-created',
                                 '--run-id', 'not-created', '--expected-source', 'unused'], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('requires Slurm', result.stderr)


if __name__ == '__main__':
    unittest.main()
