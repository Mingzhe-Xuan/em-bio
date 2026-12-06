"""Frozen GEO source identities, isolated from older checksum downloaders."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit


def validate_asset(asset):
    if (not isinstance(asset.get('id'),str) or not asset['id'] or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in asset['id'])
            or Path(asset['filename']).name!=asset['filename'] or '\\' in asset['filename']
            or type(asset['bytes']) is not int or asset['bytes']<1):raise ValueError('Literal source identity/name and published byte size required')
    parsed=urlsplit(asset['url'])
    if parsed.scheme!='https' or parsed.hostname!='ftp.ncbi.nlm.nih.gov' or parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ValueError('Frozen official GEO HTTPS source required')
    if parsed.path.split('/')[-1]!=asset['filename']:raise ValueError('Source URL/filename mismatch')
    if asset.get('checksum_policy')!='record_first_seen_SHA256_under_Slurm' or asset.get('published_sha256') is not None:
        raise ValueError('This audit requires explicit first-seen provenance, not an invented publisher checksum')
    return asset


def identity(asset):
    validate_asset(asset)
    return hashlib.sha256(json.dumps(asset,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def asset_directory(namespace,asset):
    validate_asset(asset)
    if any(p.is_symlink() for p in (Path(namespace),*Path(namespace).parents)):raise ValueError('Unlinked dataset namespace required')
    root=Path(namespace).resolve();target=root/asset['id']
    if target.is_symlink() or not target.resolve().is_relative_to(root):raise ValueError('Owned unlinked source namespace required')
    target.mkdir(mode=0o700,parents=True,exist_ok=True)
    for child in target.iterdir():
        if child.is_symlink():raise ValueError('Source namespace may not contain symlinks')
    return target
