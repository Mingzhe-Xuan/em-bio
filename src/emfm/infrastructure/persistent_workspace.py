"""Explicit, privately owned persistent artifacts outside the source checkout."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat


MINIMUM_RESERVE = 8 * 1024**3
REMOTE = 'https://github.com/Mingzhe-Xuan/em-bio.git'


def _uid():
    return os.getuid()


def _private_directory(path, uid):
    value = path.lstat()
    if not stat.S_ISDIR(value.st_mode) or value.st_uid != uid or value.st_mode & 0o077:
        raise ValueError('Existing private directory owned by the current UID required')


def validated_persistent_root(repository, storage_root):
    root = Path(storage_root)
    if not root.is_absolute() or '..' in root.parts:
        raise ValueError('Explicit absolute persistent task root required')
    for path in (root, *root.parents):
        if path.is_symlink():
            raise ValueError('Persistent root and all ancestors must be unlinked paths')
    uid = _uid()
    _private_directory(root, uid)
    marker = root / 'workspace.json'
    value = marker.lstat()
    identity = {'repository': str(Path(repository).resolve()), 'remote': REMOTE,
                'uid': uid, 'purpose': 'em-bio-persistent-scientific-artifacts-v1'}
    if (not stat.S_ISREG(value.st_mode) or value.st_uid != uid
            or value.st_size > 8192 or json.loads(marker.read_text()) != identity):
        raise ValueError('Exact existing task repository, remote and owner marker required')
    if not os.access(root, os.W_OK):
        raise ValueError('Persistent task root must be writable by the current UID')
    return root


def persistent_task_output(repository, storage_root, category, run_id, *,
                           estimated_output_bytes, scratch_bytes=64*1024**2):
    """Reserve an exclusive run on the actual owned filesystem; never migrate sources."""
    for name in (category, run_id):
        if (not isinstance(name, str) or not name or name in ('.', '..')
                or Path(name).name != name or '\\' in name or '/' in name):
            raise ValueError('Safe literal category and run basename required')
    if (type(estimated_output_bytes) is not int or estimated_output_bytes < 0
            or type(scratch_bytes) is not int or scratch_bytes < 64*1024**2):
        raise ValueError('Nonnegative output estimate and at least64MiB scratch required')
    root = validated_persistent_root(repository, storage_root)
    required = MINIMUM_RESERVE + 2 * estimated_output_bytes + scratch_bytes
    free = shutil.disk_usage(root).free
    if free < required:
        raise ValueError('Insufficient actual persistent output filesystem space above8GiB reserve')
    parent = root
    uid = _uid()
    device = root.stat().st_dev
    for name in ('runs', category):
        parent = parent / name
        if not parent.exists() and not parent.is_symlink():
            parent.mkdir(mode=0o700)
        _private_directory(parent, uid)
        if parent.stat().st_dev != device:
            raise ValueError('Output ancestors must remain on the verified storage filesystem')
    target = parent / run_id
    if target.exists() or target.is_symlink():
        raise FileExistsError('Refuse any existing persistent task run')
    target.mkdir(mode=0o700)
    _private_directory(target, uid)
    return target, {'root': str(root), 'output': str(target), 'ephemeral_output': False,
                    'owner_id': uid, 'reserve_bytes': MINIMUM_RESERVE,
                    'estimated_output_bytes': estimated_output_bytes, 'scratch_bytes': scratch_bytes,
                    'required_free_bytes': required, 'free_bytes': free,
                    'workspace_sha256': hashlib.sha256((root/'workspace.json').read_bytes()).hexdigest()}
