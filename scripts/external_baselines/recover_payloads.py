"""Bounded exact-range resource recovery using a fresh compute-node path check."""
import argparse,json,os
from contextlib import nullcontext
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['inventory','resource-root','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['inventory-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    p.add_argument('--max-bytes',type=int,default=4*2**20)
    p.add_argument('--chunk-bytes',type=int,default=2**20)
    p.add_argument('--range-seconds',type=int,default=30)
    p.add_argument('--range-retries',type=int,default=0)
    p.add_argument('--network-health-attempts',type=int,default=1,choices=(1,2,3))
    p.add_argument('--ubuntu-mirror',help='Optional approved HTTPS transport mirror; original inventory and all publisher hashes remain unchanged')
    p.add_argument('--http1-only',action='store_true',help='Explicit HTTP/1.1 transport for paths with HTTP/2 framing failures')
    transport=p.add_mutually_exclusive_group()
    transport.add_argument('--native-proxy-chain',action='store_true')
    transport.add_argument('--direct-socks',action='store_true')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:p.error('Resource recovery requires Slurm and exact source')
    import shutil
    from emfm.data.download import sha256_file,curl_chunk
    from emfm.infrastructure.external_baselines.resources import network_health
    from emfm.infrastructure.external_baselines.relay import http_relay
    from emfm.infrastructure.external_baselines.publisher_mirrors import resource_request_url
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    if sha256_file(a.inventory)!=a.inventory_sha256:raise ValueError('Exact verified inventory required')
    spec=json.loads(a.inventory.read_text())
    if (not spec.get('publisher_hashes_verified') or not spec.get('files') or a.max_bytes<1
            or not 1<=a.chunk_bytes<=2**20 or not 1<=a.range_seconds<=120 or not 0<=a.range_retries<=3):raise ValueError('Publisher-verified finite resource recovery required')
    resource_request_url('https://archive.ubuntu.com/ubuntu/pool/probe',a.ubuntu_mirror)
    root=a.resource_root.resolve();allowed=a.storage_root/'cache/external-baselines'
    if not root.is_relative_to(allowed.resolve()):raise ValueError('Task resource cache only')
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'external-baseline-resources',a.run_id,estimated_output_bytes=16*2**20,scratch_bytes=512*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'inventory_sha256':a.inventory_sha256,
            'max_bytes':a.max_bytes,'chunk_bytes':a.chunk_bytes,'range_seconds':a.range_seconds,'range_retries':a.range_retries,
            'native_proxy_chain':a.native_proxy_chain,'direct_socks':a.direct_socks,'network_health_attempts':a.network_health_attempts,'storage':storage}
    if a.ubuntu_mirror is not None:record['ubuntu_mirror']=a.ubuntu_mirror
    if a.http1_only:record['http1_only']=True
    (output/'config.json').write_text(json.dumps(record,indent=2))
    health=network_health(attempts=a.network_health_attempts,**({'direct_socks':True} if a.direct_socks else {}))
    (output/'network-health.json').write_text(json.dumps(health,indent=2))
    used=0;ready=[];work=allowed/'http-recovery-parts';work.mkdir(parents=True,exist_ok=True)
    with (nullcontext() if a.native_proxy_chain or a.direct_socks else http_relay()) as proxy:
        if not a.native_proxy_chain and not a.direct_socks:
            os.environ.update(HTTP_PROXY=proxy,HTTPS_PROXY=proxy,ALL_PROXY='socks5h://127.0.0.1:1080')
        for name,item in spec['files'].items():
            final=root/name
            if not final.resolve().is_relative_to(root):raise ValueError('Safe resource member required')
            if final.exists():
                if final.stat().st_size!=item['size'] or sha256_file(final)!=item['sha256']:raise ValueError('Existing final resource mismatch')
                ready.append(name);continue
            temporary=work/(item['sha256']+'.partial');prefix=final.with_name(final.name+'.sftp-partial')
            if not temporary.exists() and prefix.exists():
                length=prefix.stat().st_size
                if length>item['size']:raise ValueError('Existing prefix too large')
                with prefix.open('rb') as source,temporary.open('xb') as target:
                    remaining=length
                    while remaining:
                        block=source.read(min(2**20,remaining))
                        if not block:raise ValueError('Stable opaque prefix read required')
                        target.write(block);remaining-=len(block)
            offset=temporary.stat().st_size if temporary.exists() else 0
            while offset<item['size'] and used<a.max_bytes:
                end=min(item['size'],offset+a.chunk_bytes,offset+a.max_bytes-used)-1
                b=curl_chunk(resource_request_url(item['publisher_url'],a.ubuntu_mirror),offset,end,item['size'],max_time=a.range_seconds,
                             retries=a.range_retries,native_proxy_chain=a.native_proxy_chain,
                             **({'http1_only':True} if a.http1_only else {}),
                             **({'proxy_url':'socks5h://127.0.0.1:1080'} if a.direct_socks else {}))
                with temporary.open('ab') as stream:stream.write(b)
                offset+=len(b);used+=len(b)
                progress={'ready':ready,'current':name,'verified_range_prefix_bytes':offset,'network_bytes':used}
                (output/'progress.json').write_text(json.dumps(progress,indent=2));print(json.dumps(progress),flush=True)
            if offset==item['size']:
                if sha256_file(temporary)!=item['sha256']:raise ValueError('Full publisher SHA mismatch; no final adoption')
                final.parent.mkdir(parents=True,exist_ok=True)
                try:os.link(temporary,final)
                except FileExistsError:
                    if sha256_file(final)!=item['sha256']:raise ValueError('Conflicting resource writer')
                ready.append(name)
            if used>=a.max_bytes:break
    complete=len(ready)==len(spec['files'])
    if complete:
        final=root/'resource-manifest.json'
        if final.exists():
            if sha256_file(final)!=a.inventory_sha256:raise ValueError('Existing ready manifest mismatch')
        else:
            temporary=final.with_name(final.name+'.http-verified');shutil.copyfile(a.inventory,temporary);temporary.replace(final)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'resource_store_complete':complete,'ready':ready,'network_bytes':used},indent=2))


if __name__=='__main__':main()
