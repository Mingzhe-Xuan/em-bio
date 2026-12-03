"""Acquire fixed original annotations and source files, with full reference SHA checks."""

import argparse
from functools import partial
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('data/sciplex3/sources'))
    parser.add_argument('--geo-resolve-address', action='append', default=[])
    parser.add_argument('--resolve-source')
    parser.add_argument('--chunk-mib', type=int, choices=(1, 2, 4, 8), default=4)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real source-annotation acquisition requires Slurm')
    if bool(args.geo_resolve_address) != bool(args.resolve_source):
        parser.error('Explicit GEO DNS addresses and their lookup source are required together')
    for address in args.geo_resolve_address:
        try:
            if not ipaddress.ip_address(address).is_global:
                raise ValueError('Public GEO addresses required')
        except ValueError as error:
            parser.error(str(error))
    if args.output.is_absolute() or '..' in args.output.parts or args.output.parts[:1] != ('data',):
        parser.error('Source output must be a relative directory under task data')
    from emfm.data.download import curl_chunk, download_file, sha256_file

    started = time.perf_counter()
    commit = os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    names = [asset['filename'] for asset in manifest['assets']]
    if len(set(names)) != len(names):
        raise ValueError('Source asset names must be unique')
    records = []
    for asset in manifest['assets']:
        parsed = urlsplit(asset['url'])
        if (Path(asset['filename']).name != asset['filename'] or asset['filename'] in ('.', '..')
                or parsed.scheme != 'https' or parsed.hostname not in
                ('raw.githubusercontent.com', 'ftp.ncbi.nlm.nih.gov')):
            raise ValueError('Unexpected original-source filename or host')
        cache = args.geo_resolve_address if parsed.hostname == 'ftp.ncbi.nlm.nih.gov' else []
        path = args.output / asset['filename']
        artifact_preexisted = path.is_file()
        download_file(asset['url'], path, asset['size'], asset['observed_reference_sha256'],
                      chunk_bytes=args.chunk_mib * 2**20,
                      progress=lambda value: print(value, flush=True),
                      fetch=partial(curl_chunk, direct=True, resolve_addresses=cache))
        record = {'filename': asset['filename'], 'url': asset['url'], 'size': path.stat().st_size,
                  'existing_complete_file_revalidated': artifact_preexisted,
                  'observed_reference_sha256': sha256_file(path), 'checksum_scope': asset['checksum_scope'],
                  'task_dns_cache': {'addresses': cache, 'source': args.resolve_source if cache else None}}
        records.append(record)
        print(json.dumps(record), flush=True)
    result = {'commit': commit, 'job_id': os.environ['SLURM_JOB_ID'],
              'manifest': str(args.manifest), 'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
              'output': str(args.output), 'assets': records,
              'chunk_mib': args.chunk_mib,
              'seconds': time.perf_counter() - started,
              'scope': 'Reference byte integrity only; biological identity join/QC not yet performed'}
    Path(f"logs/source-assets-{os.environ['SLURM_JOB_ID']}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
