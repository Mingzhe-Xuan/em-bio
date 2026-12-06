"""Bounded authenticated HTTP chunks, without parsing or whole-source hashing."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import urlsplit
from .assets import asset_directory,identity,validate_asset


def fetch_range(url,start,end,total,*,socks_proxy,http_proxy,runner=subprocess.run):
    if socks_proxy!='socks5h://127.0.0.1:1080':raise ValueError('Existing task loopback SOCKS required')
    proxy=urlsplit(http_proxy)
    if proxy.scheme!='http' or proxy.hostname!='127.0.0.1' or proxy.port is None or proxy.username or proxy.password or proxy.path not in ('','/'):
        raise ValueError('Explicit existing loopback HTTP chain required')
    if not 0<=start<=end<total or end-start+1>8*2**20:raise ValueError('Bounded exact HTTP range required')
    with tempfile.TemporaryDirectory(prefix='emfm-rna-age-range-') as temporary:
        root=Path(temporary);header=root/'headers';body=root/'body'
        command=['curl','--disable','--fail','--silent','--show-error','--location','--proto','=https','--proto-redir','=https',
            '--connect-timeout','8','--max-time','60','--retry','0','--range',f'{start}-{end}','--max-filesize',str(end-start+1),
            '--dump-header',str(header),'--output',str(body),'--write-out','%{http_code}\t%{url_effective}',
            '--preproxy',socks_proxy,'--proxy',http_proxy,'--noproxy','',url]
        try:response=runner(command,check=True,capture_output=True,text=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f'Bounded GEO transfer failed (curl {error.returncode}): {(error.stderr or "")[-1500:]}') from error
        status,effective=response.stdout.strip().split('\t',1);text=header.read_text(encoding='latin-1')
        ranges=re.findall(r'^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$',text,re.I|re.M)
        exact=status=='206' and ranges and tuple(map(int,ranges[-1]))==(start,end,total)
        complete=status=='200' and start==0 and end==total-1
        if not (exact or complete) or urlsplit(effective).scheme!='https':raise ValueError('Response does not match exact published source range')
        raw=body.read_bytes()
        if len(raw)!=end-start+1:raise ValueError('Incomplete source chunk')
        def last(name):
            values=re.findall(r'^'+name+r':\s*(.*?)\s*$',text,re.I|re.M)
            return values[-1] if values else None
        return raw,{'status':int(status),'effective_url':effective,'etag':last('etag'),'last_modified':last('last-modified'),'content_type':last('content-type')}


def stage_assets(namespace,assets,*,chunk_bytes,byte_budget,fetch):
    if type(chunk_bytes) is not int or not 0<chunk_bytes<=8*2**20 or type(byte_budget) is not int or byte_budget<1:raise ValueError('Positive bounded stage sizes required')
    spent=0;progress=[]
    for asset in assets:
        validate_asset(asset);root=asset_directory(namespace,asset);marker=root/'asset.json';spec={'asset':asset,'identity':identity(asset),'chunk_bytes':chunk_bytes}
        if marker.exists():
            if json.loads(marker.read_text())!=spec:raise ValueError('Existing source identity/chunk layout differs; refusing overwrite')
        else:
            with marker.open('x') as stream:json.dump(spec,stream,indent=2)
        staged=0;prior_http=[]
        for start in range(0,asset['bytes'],chunk_bytes):
            end=min(start+chunk_bytes,asset['bytes'])-1;size=end-start+1;name=str(start).zfill(12)+'-'+str(end).zfill(12);payload=root/(name+'.chunk');record=root/(name+'.json')
            if payload.exists() or record.exists():
                if not payload.exists() or not record.exists():raise ValueError('Incomplete source transaction retained; explicit review required')
                metadata=json.loads(record.read_text())
                if metadata['start']!=start or metadata['end']!=end or metadata['asset_identity']!=spec['identity'] or payload.stat().st_size!=size:raise ValueError('Existing source range metadata invalid')
                prior_http.append(metadata['http']);staged+=size;continue
            if size>byte_budget-spent:break
            raw,http=fetch(asset['url'],start,end,asset['bytes'])
            if len(raw)!=size:raise ValueError('Incorrect source bytes, chunk not created')
            for previous in prior_http:
                for key in ['etag','last_modified']:
                    if previous.get(key) and http.get(key) and previous[key]!=http[key]:raise ValueError('Remote source changed during staging')
            metadata={'start':start,'end':end,'bytes':size,'sha256':hashlib.sha256(raw).hexdigest(),'asset_identity':spec['identity'],'http':http}
            pending=root/(name+'.pending')
            if pending.exists():raise ValueError('Unconfirmed pending chunk retained; do not overwrite')
            with pending.open('xb') as stream:stream.write(raw);stream.flush()
            with record.open('x') as stream:json.dump(metadata,stream,indent=2)
            pending.replace(payload);prior_http.append(http);staged+=size;spent+=size
        progress.append({'asset':asset['id'],'staged_bytes':staged,'expected_bytes':asset['bytes'],'exact_length_staged':staged==asset['bytes']})
    return {'bytes_downloaded_this_call':spent,'assets':progress,'all_exact_lengths_staged':all(p['exact_length_staged'] for p in progress),'scientific_integrity_not_yet_certified':True}
