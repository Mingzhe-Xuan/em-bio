"""Require independent successful producer status and immutable input artifacts."""
import json
from pathlib import Path
from emfm.data.download import sha256_file


def validated_input(directory, manifest_sha, status_path, status_sha, asset_sha):
    directory, status_path = Path(directory), Path(status_path)
    manifest = directory/'completed.json'
    if manifest.is_symlink() or status_path.is_symlink() or sha256_file(manifest) != manifest_sha or sha256_file(status_path) != status_sha:
        raise ValueError('Exact unlinked input manifest and independent durable status hashes required')
    parent, status = json.loads(manifest.read_text()), json.loads(status_path.read_text())
    if (not parent.get('complete') or parent['source_asset']['sha256'] != asset_sha
            or parent['protocol']['asset']['sha256'] != asset_sha or parent['filters_applied']
            or status['job_id'] != parent['job_id'] or status['source_commit'] != parent['source_commit'] or status['exit_code'] != 0):
        raise ValueError('Complete unfiltered exact-source input and independently successful matching producer required')
    required = {'counts-cells-by-genes.npz', 'metadata.csv.gz', 'genes.csv.gz', 'audit.json', 'r-summary.tsv'}
    if not required <= set(parent['artifacts']):
        raise ValueError('Every required original paired input artifact must be declared')
    for name, record in parent['artifacts'].items():
        path = directory/name
        if (Path(name).name != name or name in ('.', '..') or '/' in name or '\\' in name or path.is_symlink()
                or not path.is_file() or path.stat().st_size != record['size'] or sha256_file(path) != record['sha256']):
            raise ValueError('Every original input artifact must retain its full size and SHA')
    return parent
