"""Recover bounded model parts from a fully verified, preserved upload prefix."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from emfm.data.download import sha256_file


def validate_plan(plan, asset):
    if (plan.get('source_asset') != asset or Path(asset['filename']).name != asset['filename']
            or asset['filename'] in ('.', '..') or type(asset['size']) is not int or asset['size'] < 1
            or not re.fullmatch(r'[0-9a-f]{64}', asset['sha256'])
            or type(plan.get('chunk_bytes')) is not int or not 1 <= plan['chunk_bytes'] <= 2**21):
        raise ValueError('Exact publisher asset and bounded canonical part size required')
    offset = 0
    for index, part in enumerate(plan.get('parts', [])):
        size = min(plan['chunk_bytes'], asset['size'] - offset)
        if (any(type(part.get(k)) is not int for k in ('index', 'offset', 'size'))
                or part['index'] != index or part['offset'] != offset or part['size'] != size or size <= 0
                or not re.fullmatch(r'[0-9a-f]{64}', part.get('sha256', ''))):
            raise ValueError('Whole contiguous ordered canonical part plan required')
        offset += size
    if not plan.get('parts') or offset != asset['size']:
        raise ValueError('Every canonical part through the full publisher asset required')


def split_verified_prefix(prefix, directory, plan, asset, expected_size, expected_sha256):
    validate_plan(plan, asset)
    prefix, directory = Path(prefix), Path(directory)
    if (type(expected_size) is not int or not 0 <= expected_size <= asset['size']
            or not re.fullmatch(r'[0-9a-f]{64}', expected_sha256)
            or (expected_size == asset['size'] and expected_sha256 != asset['sha256'])):
        raise ValueError('Exact complete prefix identity and publisher hash when full required')
    if (prefix.is_symlink() or directory.is_symlink() or not prefix.is_file()
            or prefix.resolve().is_relative_to(directory.resolve()) or prefix.stat().st_size != expected_size):
        raise ValueError('Separate regular original prefix and destination required')
    identity = lambda p: (p.stat().st_dev, p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns)
    before = identity(prefix)
    if sha256_file(prefix) != expected_sha256:
        raise ValueError('Entire preserved prefix SHA must match the exact original source prefix')
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'manifest.json'
    if manifest.is_symlink():
        raise ValueError('Part manifest must not be a symlink')
    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError('Refuse a different existing canonical manifest')
    else:
        with manifest.open('x') as stream:
            json.dump(plan, stream, indent=2)
    parts = []
    with prefix.open('rb') as stream:
        for part in plan['parts']:
            size = min(part['size'], expected_size - part['offset'])
            if size <= 0:
                break
            payload = stream.read(size)
            actual = hashlib.sha256(payload).hexdigest()
            complete = size == part['size']
            if len(payload) != size or (complete and actual != part['sha256']):
                raise ValueError('Preserved complete part differs from the exact source part')
            name = 'part-' + str(part['index']).zfill(5) + '.bin.sftp-partial'
            target = directory / name
            if target.is_symlink():
                raise ValueError('Part target must not be a symlink')
            reused = target.exists()
            if reused:
                if not target.is_file() or target.stat().st_size != size or sha256_file(target) != actual:
                    raise ValueError('Refuse to overwrite a different existing part or prefix')
            else:
                descriptor, temporary_name = tempfile.mkstemp(prefix='.prefix-part-', dir=directory)
                temporary = Path(temporary_name)
                try:
                    with os.fdopen(descriptor, 'wb') as output:
                        output.write(payload); output.flush(); os.fsync(output.fileno())
                    if sha256_file(temporary) != actual:
                        raise ValueError('Prefix part changed during materialization')
                    os.link(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
            parts.append(dict(index=part['index'], offset=part['offset'], size=size, sha256=actual,
                              filename=name, complete_part=complete, reused=reused))
    if identity(prefix) != before:
        raise ValueError('Preserved source prefix changed during verification or splitting')
    return dict(prefix_size=expected_size, prefix_sha256=expected_sha256, parts=parts,
                source_prefix_preserved=True, full_model_adopted=False)
