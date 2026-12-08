"""Frozen external gene sets, exact symbol matching, no online enrichment."""
import gzip
import json
from pathlib import Path
from emfm.data.download import sha256_file


def read_gmt(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    result = {}
    with opener(path, 'rt', encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip():
                continue
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) < 3 or not fields[0] or fields[0] in result:
                raise ValueError('Unique nonempty GMT terms and explicit gene symbols required')
            result[fields[0]] = {g.strip() for g in fields[2:] if g.strip()}
    if not result:
        raise ValueError('Empty annotation database')
    return result


def frozen_annotations(manifest_path, expected_sha, resource_root):
    path, root = Path(manifest_path), Path(resource_root).resolve()
    if path.is_symlink() or sha256_file(path) != expected_sha:
        raise ValueError('Frozen annotation manifest SHA required')
    manifest = json.loads(path.read_text())
    if manifest.get('species') != 'Homo sapiens' or not manifest.get('databases'):
        raise ValueError('Explicit human annotation resources required')
    result, audit = {}, []
    for spec in manifest['databases']:
        p = root / spec['file']
        if (spec['name'] in result or spec.get('format') != 'gmt_symbol'
                or not spec.get('version') or not spec.get('downloaded_at') or not spec.get('url')
                or p.is_symlink() or not p.resolve().is_relative_to(root)
                or p.stat().st_size != spec['size'] or sha256_file(p) != spec['sha256']):
            raise ValueError('Unique, versioned, full-SHA human symbol GMT required')
        result[spec['name']] = read_gmt(p)
        audit.append({**spec, 'terms': len(result[spec['name']])})
    return result, audit
