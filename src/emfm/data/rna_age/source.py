"""Slurm-side full source hashes, gzip validation and immutable first-seen record."""
import gzip
import hashlib
import json
from pathlib import Path
from .assets import asset_directory,identity
from emfm.data.download import sha256_file


def verified_source(namespace,asset,*,max_uncompressed_bytes):
    if type(max_uncompressed_bytes) is not int or max_uncompressed_bytes<1:raise ValueError('Explicit decompression cap required')
    root=asset_directory(namespace,asset);marker=json.loads((root/'asset.json').read_text())
    if marker['identity']!=identity(asset) or marker['asset']!=asset:raise ValueError('Frozen source identity required')
    if type(marker['chunk_bytes']) is not int or not 0<marker['chunk_bytes']<=8*2**20:raise ValueError('Invalid frozen chunk size')
    packed=root/asset['filename'];source_record=root/'first-seen-source.json'
    if packed.exists():
        if not source_record.exists():raise ValueError('Existing packed source lacks first-seen provenance')
        record=json.loads(source_record.read_text())
        if record['asset_identity']!=identity(asset) or packed.stat().st_size!=asset['bytes'] or sha256_file(packed)!=record['source_sha256']:raise ValueError('Existing source failed frozen whole SHA')
    else:
        temporary=packed.with_name(packed.name+'.assembling')
        if temporary.exists() or source_record.exists():raise ValueError('Unconfirmed assembly retained; refusing overwrite')
        digest=hashlib.sha256();total=0;http=[]
        with temporary.open('xb') as stream:
            for start in range(0,asset['bytes'],marker['chunk_bytes']):
                end=min(start+marker['chunk_bytes'],asset['bytes'])-1;name=str(start).zfill(12)+'-'+str(end).zfill(12)
                piece=root/(name+'.chunk');metadata=json.loads((root/(name+'.json')).read_text());raw=piece.read_bytes()
                if (metadata['asset_identity']!=identity(asset) or metadata['start']!=start or metadata['end']!=end or len(raw)!=end-start+1
                        or hashlib.sha256(raw).hexdigest()!=metadata['sha256']):raise ValueError('Full source chunk SHA/range verification failed')
                for previous in http:
                    for key in ('etag','last_modified'):
                        if previous.get(key) and metadata['http'].get(key) and previous[key]!=metadata['http'][key]:raise ValueError('Inconsistent source HTTP validators')
                http.append(metadata['http']);stream.write(raw);digest.update(raw);total+=len(raw)
        if total!=asset['bytes']:raise ValueError('Incomplete published source length')
        record={'asset_identity':identity(asset),'asset':asset,'source_sha256':digest.hexdigest(),'source_bytes':total,'publisher_checksum_available':False,
            'independent_publisher_checksum_verified':False,'first_seen_SHA_is_TOFU':True,'chunks':len(http),'http_snapshots':http}
        with source_record.open('x') as stream:json.dump(record,stream,indent=2)
        temporary.replace(packed)
    plain=root/(asset['filename'][:-3] if asset['filename'].endswith('.gz') else asset['filename']+'.uncompressed')
    plain_record=root/'uncompressed-source.json'
    if plain.exists():
        metadata=json.loads(plain_record.read_text())
        if metadata['packed_sha256']!=record['source_sha256'] or plain.stat().st_size!=metadata['bytes'] or sha256_file(plain)!=metadata['sha256']:raise ValueError('Existing uncompressed source failed frozen SHA')
        if metadata['bytes']>max_uncompressed_bytes:raise ValueError('Declared decompression budget exceeded by existing source')
    else:
        temporary=plain.with_name(plain.name+'.decompressing')
        if temporary.exists() or plain_record.exists():raise ValueError('Unconfirmed decompression retained; refusing overwrite')
        digest=hashlib.sha256();size=0
        with gzip.open(packed,'rb') as source,temporary.open('xb') as target:
            for block in iter(lambda:source.read(2**20),b''):
                size+=len(block)
                if size>max_uncompressed_bytes:raise ValueError('Declared decompression budget exceeded; source retained')
                target.write(block);digest.update(block)
        metadata={'packed_sha256':record['source_sha256'],'sha256':digest.hexdigest(),'bytes':size,'gzip_full_stream_CRC_passed':True}
        with plain_record.open('x') as stream:json.dump(metadata,stream,indent=2)
        temporary.replace(plain)
    return plain,{'source':record,'uncompressed':metadata}
