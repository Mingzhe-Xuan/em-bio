"""Fill missing canonical resource parts without changing old prefixes or SHA gates."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .download import sha256_file


def download_missing_parts(directory,asset,fetch,*,workers=4,progress=print):
    directory=Path(directory);manifest=directory/'manifest.json'
    if directory.is_symlink() or manifest.is_symlink():raise ValueError('Regular exact resource-part directory required')
    plan=json.loads(manifest.read_text())
    if (plan['source_asset']!=asset or type(plan['chunk_bytes']) is not int or not 1<=plan['chunk_bytes']<=2*1024**2
            or type(workers) is not int or not 1<=workers<=4 or type(asset['size']) is not int or asset['size']<1
            or Path(asset['filename']).name!=asset['filename'] or asset['filename'] in ('.','..')
            or len(asset['sha256'])!=64 or any(c not in '0123456789abcdef' for c in asset['sha256'])
            or asset.get('publisher_lfs_sha256') not in (None,asset['sha256'])):
        raise ValueError('Exact publisher, bounded2MiB parts and at most four workers required')
    offset=0
    for i,part in enumerate(plan['parts']):
        size=min(plan['chunk_bytes'],asset['size']-offset)
        if (type(part['index']) is not int or part['index']!=i or part['offset']!=offset
                or part['size']!=size or size<=0 or len(part['sha256'])!=64
                or any(c not in '0123456789abcdef' for c in part['sha256'])):
            raise ValueError('Full contiguous canonical resource-part plan required')
        offset+=size
    if not plan['parts'] or offset!=asset['size']:raise ValueError('Part plan must cover complete publisher asset')
    missing=[];existing=[];incoming=[]
    for part in plan['parts']:
        path=directory/f"part-{part['index']:05d}.bin";prefix=Path(str(path)+'.sftp-partial')
        if path.is_symlink() or prefix.is_symlink():raise ValueError('Resource part/prefix must not be a symlink')
        if path.exists():
            if not path.is_file() or path.stat().st_size!=part['size'] or sha256_file(path)!=part['sha256']:
                raise ValueError('Old formal part must have full canonical SHA before network')
            existing.append(part['index']);continue
        if prefix.exists():
            if not prefix.is_file() or prefix.stat().st_size>part['size']:raise ValueError('Regular bounded old prefix required')
            if prefix.stat().st_size==part['size']:
                if sha256_file(prefix)!=part['sha256']:raise ValueError('Complete old prefix must have canonical SHA')
                incoming.append((part,prefix));continue
        missing.append(part)
    def publish(part,payload):
        if len(payload)!=part['size'] or hashlib.sha256(payload).hexdigest()!=part['sha256']:
            raise ValueError('Downloaded range must match full canonical part size and SHA')
        fd,name=tempfile.mkstemp(prefix='.http-part-',dir=directory);temp=Path(name)
        try:
            with os.fdopen(fd,'wb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
            os.link(temp,directory/f"part-{part['index']:05d}.bin")
        finally:temp.unlink(missing_ok=True)
        return part['index']
    promoted=[publish(part,path.read_bytes()) for part,path in incoming]
    downloaded=[]
    def fetch_one(part):
        payload=fetch(asset['publisher_url'],part['offset'],part['offset']+part['size']-1,asset['size'])
        return publish(part,payload)
    # Fixed waves stop before starting more requests after any failed wave.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(missing),workers):
            futures=[pool.submit(fetch_one,p) for p in missing[start:start+workers]]
            errors=[]
            for future in futures:
                try:downloaded.append(future.result())
                except Exception as error:errors.append(error)
            progress(json.dumps({'formal_parts':len(existing)+len(promoted)+len(downloaded),'total_parts':len(plan['parts'])}))
            if errors:raise errors[0]
    return {'total_parts':len(plan['parts']),'existing_indices':existing,'promoted_indices':promoted,
        'downloaded_indices':downloaded,'all_part_hashes_verified':True,'full_model_adopted':False}
