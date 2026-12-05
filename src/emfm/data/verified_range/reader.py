"""Read-only file interface; every returned byte belongs to a verified part."""
from collections import OrderedDict
import hashlib
import io
import json
import os
from pathlib import Path
import re


def validate_manifest(payload, expected_sha256, asset, full_source_sha256):
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError('Exact manifest SHA-256 required')
    manifest = json.loads(payload)
    if (manifest.get('schema_version') != 1 or manifest.get('asset') != asset
            or manifest.get('full_source_sha256') != full_source_sha256
            or not re.fullmatch('[0-9a-f]{64}', full_source_sha256)):
        raise ValueError('Exact source asset and complete observed source SHA required')
    size, part = asset['size'], manifest.get('part_size')
    if type(size) is not int or size < 1 or type(part) is not int or not 1 <= part <= 2**20:
        raise ValueError('Positive source size and bounded part size required')
    digests = manifest.get('part_sha256')
    if (not isinstance(digests, list) or len(digests) != (size + part - 1)//part
            or any(not isinstance(s, str) or not re.fullmatch('[0-9a-f]{64}', s) for s in digests)):
        raise ValueError('Exactly one SHA-256 per canonical source part required')
    return manifest


class VerifiedRangeReader(io.RawIOBase):
    """fetch(start,end,total)->bytes; no model/data interpretation is performed here.

    A complete *source* hash anchors the manifest. Only requested parts are
    verified at the target, so this interface never adopts a complete target file.
    """

    def __init__(self, manifest, cache, fetch, *, max_new_bytes, memory_parts=4):
        super().__init__()
        if type(max_new_bytes) is not int or max_new_bytes < 0 or type(memory_parts) is not int or memory_parts < 1:
            raise ValueError('Explicit nonnegative network budget and positive memory cache required')
        self.size = manifest['asset']['size']
        self.part_size = manifest['part_size']
        self.digests = manifest['part_sha256']
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        if self.cache.is_symlink():
            raise ValueError('Unlinked task-specific cache required')
        self.fetch = fetch
        self.max_new_bytes = max_new_bytes
        self.memory_parts = memory_parts
        self.memory = OrderedDict()
        self.offset = 0
        self.network_bytes = 0
        self.network_requests = 0
        self.verified_parts = set()
        self.cache_hits = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        self._checkClosed()
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        self._checkClosed()
        if whence not in (io.SEEK_SET, io.SEEK_CUR, io.SEEK_END):
            raise ValueError('Invalid whence')
        target = offset + (0 if whence == io.SEEK_SET else self.offset if whence == io.SEEK_CUR else self.size)
        if not isinstance(target, int) or target < 0:
            raise ValueError('Nonnegative integer seek position required')
        self.offset = target
        return target

    def _part(self, index):
        if index in self.memory:
            self.memory.move_to_end(index)
            return self.memory[index]
        path = self.cache / f'{index:08d}.part'
        start = index * self.part_size
        end = min(start + self.part_size, self.size) - 1
        size = end - start + 1
        if path.exists() or path.is_symlink():
            if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
                raise ValueError('Invalid canonical cache part; refusing overwrite')
            payload = path.read_bytes()
            self.cache_hits += 1
        else:
            if self.network_bytes + size > self.max_new_bytes:
                raise RuntimeError('Explicit new-byte budget exhausted')
            self.network_requests += 1
            payload = self.fetch(start, end, self.size)
            # Count bytes even when validation subsequently fails.
            self.network_bytes += len(payload)
        if len(payload) != size or hashlib.sha256(payload).hexdigest() != self.digests[index]:
            raise ValueError('Source part SHA-256/length mismatch; no bytes returned')
        if not path.exists():
            temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
            try:
                with temporary.open('xb') as stream:
                    stream.write(payload)
                # Production callers hold an exclusive dataset-view lock.
                if path.exists():
                    raise FileExistsError('Concurrent cache write refused')
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        self.verified_parts.add(index)
        self.memory[index] = payload
        if len(self.memory) > self.memory_parts:
            self.memory.popitem(last=False)
        return payload

    def read(self, size=-1):
        self._checkClosed()
        if size is None or size < 0:
            size = max(0, self.size - self.offset)
        end = min(self.offset + size, self.size)
        if end <= self.offset:
            return b''
        # Protect against accidental whole-file materialization via fileobj.
        if end - self.offset > 32 * 2**20:
            raise ValueError('Single read exceeds explicit 32 MiB memory bound')
        result = []
        while self.offset < end:
            index, inside = divmod(self.offset, self.part_size)
            part = self._part(index)
            count = min(end - self.offset, len(part) - inside)
            result.append(part[inside:inside + count])
            self.offset += count
        return b''.join(result)

    def readinto(self, buffer):
        view = memoryview(buffer).cast('B')
        data = self.read(len(view))
        view[:len(data)] = data
        return len(data)

    def receipt(self):
        return {'verified_part_indices': sorted(self.verified_parts), 'part_size': self.part_size,
                'network_requests': self.network_requests, 'network_bytes': self.network_bytes,
                'cache_hits': self.cache_hits, 'complete_target_file_adopted': False}
