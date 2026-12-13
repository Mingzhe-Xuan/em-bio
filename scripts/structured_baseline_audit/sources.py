"""Verify or retrieve the immutable author files used by the source audit."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import urllib.request


def inventory(manifest, root):
    root = Path(root).resolve()
    result = []
    for name, method in manifest['methods'].items():
        revision = method['revision']
        repository = method['repository']
        if (not re.fullmatch(r'[a-z0-9_-]+', name)
                or not re.fullmatch(r'[0-9a-f]{40}', revision)
                or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository)):
            raise ValueError('Immutable method name, repository and commit required')
        for item in method['files']:
            path = PurePosixPath(item['path'])
            if path.is_absolute() or '..' in path.parts or '\\' in item['path']:
                raise ValueError('Relative author path required')
            url = 'https://raw.githubusercontent.com/' + repository + '/' + revision + '/' + path.as_posix()
            target = root / name / revision / Path(*path.parts)
            if not target.resolve().is_relative_to(root) or item['source_url'] != url:
                raise ValueError('Task cache and exact immutable raw source URL required')
            result.append((target, item))
    return result


def validate_bytes(raw, item):
    blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    if (len(raw) != item['size'] or hashlib.sha256(raw).hexdigest() != item['sha256']
            or blob != item['git_blob_sha1']):
        raise ValueError('Author size, Git blob SHA-1 and SHA-256 must all match')


def verify(manifest, root):
    records = inventory(manifest, root)
    for target, item in records:
        validate_bytes(target.read_bytes(), item)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('configs/structured-baseline-audit-v1.json'))
    parser.add_argument('--root', type=Path, default=Path('cache/structured-baseline-audit'))
    parser.add_argument('--download', action='store_true', help='Retrieve missing original files; never replace a changed cached file')
    parser.add_argument('--proxy', help='Explicit HTTP(S) proxy for public source retrieval')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    records = inventory(manifest, args.root)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(
        {'http': args.proxy, 'https': args.proxy}) if args.proxy else urllib.request.ProxyHandler())
    for target, item in records:
        if not target.exists() and args.download:
            request = urllib.request.Request(item['source_url'], headers={'User-Agent': 'em-bio-source-audit'})
            with opener.open(request, timeout=35) as response:
                raw = response.read(item['size'] + 1)
            validate_bytes(raw, item)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.partial')
            temporary.write_bytes(raw)
            temporary.replace(target)
        validate_bytes(target.read_bytes(), item)
    print('VERIFIED_AUTHOR_FILES', len(records))


if __name__ == '__main__':
    main()
