"""Adopt a complete publisher asset from checked, contiguous SFTP resource parts."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .download import sha256_file


def assemble_checked_parts(directory, destination, asset, part_suffix='.bin'):
    directory, destination = Path(directory), Path(destination)
    name = asset['filename']
    if part_suffix not in ('.bin','.bin.sftp-partial'):
        raise ValueError('Exact formal-part or temporary-incoming filename suffix required')
    if (Path(name).name != name or name in ('.', '..') or destination.name != name
            or type(asset['size']) is not int or asset['size'] <= 0
            or len(asset['sha256']) != 64 or any(c not in '0123456789abcdef' for c in asset['sha256'])):
        raise ValueError('Positive publisher asset with a safe, exact filename required')
    if asset.get('publisher_lfs_sha256') not in (None, asset['sha256']):
        raise ValueError('Publisher LFS and asset SHA must agree')
    plan = json.loads((directory / 'manifest.json').read_text())
    if plan['source_asset'] != asset or type(plan['chunk_bytes']) is not int or plan['chunk_bytes'] < 1:
        raise ValueError('Part manifest must describe the exact publisher asset')
    offset = 0
    for index, part in enumerate(plan['parts']):
        expected_size = min(plan['chunk_bytes'], asset['size'] - offset)
        if (part['index'] != index or part['offset'] != offset or part['size'] != expected_size or expected_size <= 0
                or len(part['sha256']) != 64 or any(c not in '0123456789abcdef' for c in part['sha256'])):
            raise ValueError('Complete contiguous, ordered resource parts required')
        offset += part['size']
    if not plan['parts'] or offset != asset['size']:
        raise ValueError('Part manifest must cover the entire publisher asset')
    if destination.is_symlink():
        raise ValueError('Formal asset must not be a symlink')
    if destination.exists():
        if not destination.is_file() or destination.stat().st_size != asset['size'] or sha256_file(destination) != asset['sha256']:
            raise ValueError('Existing formal asset differs; refusing to overwrite it')
        return {'filename': name, 'size': asset['size'], 'sha256': asset['sha256'], 'already_present': True,
                'parts': len(plan['parts']), 'full_publisher_sha256_verified': True}
    for part in plan['parts']:
        path = directory / f"part-{part['index']:05d}{part_suffix}"
        if path.is_symlink() or not path.is_file() or path.stat().st_size != part['size']:
            raise ValueError('All complete, regular resource parts must exist before assembly')
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix='.' + name + '.assembling-', dir=destination.parent)
    temporary = Path(temporary_name)
    full = hashlib.sha256()
    try:
        with os.fdopen(descriptor, 'wb') as output:
            for part in plan['parts']:
                digest, size = hashlib.sha256(), 0
                with (directory / f"part-{part['index']:05d}{part_suffix}").open('rb') as source:
                    while block := source.read(2**20):
                        size += len(block)
                        digest.update(block)
                        full.update(block)
                        output.write(block)
                if size != part['size'] or digest.hexdigest() != part['sha256']:
                    raise ValueError('Complete resource part SHA256 mismatch')
            output.flush()
            os.fsync(output.fileno())
        if temporary.stat().st_size != asset['size'] or full.hexdigest() != asset['sha256']:
            raise ValueError('Full publisher asset SHA256 mismatch')
        # link is atomic and refuses an existing target on both Linux and Windows.
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {'filename': name, 'size': asset['size'], 'sha256': asset['sha256'], 'already_present': False,
            'parts': len(plan['parts']), 'full_publisher_sha256_verified': True}
