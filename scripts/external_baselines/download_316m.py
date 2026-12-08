"""Strict bounded publisher download to persistent storage, exclusively in Slurm."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--expected-source',required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--chunk-bytes',type=int,default=2**20);p.add_argument('--range-seconds',type=int,default=45)
    p.add_argument('--range-retries',type=int,default=0)
    p.add_argument('--transport',choices=['http-relay','direct-socks'],default='http-relay')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:p.error('Model asset validation requires Slurm and exact source')
    if not 1<=a.chunk_bytes<=2**20 or not 1<=a.range_seconds<=120 or not 0<=a.range_retries<=3:p.error('Finite verified-range controls required')
    from functools import partial
    from contextlib import nullcontext
    from emfm.data.download import download_file,curl_chunk,sha256_file
    from emfm.infrastructure.external_baselines.resources import network_health
    from emfm.infrastructure.external_baselines.relay import http_relay
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'external-baseline-resources',a.run_id,estimated_output_bytes=16*2**20,scratch_bytes=512*2**20)
    manifest=Path(__file__).resolve().parents[2]/'configs/geneformer-v2-316m-assets.json';spec=json.loads(manifest.read_text())
    target=a.storage_root/'models/geneformer-v2-316m-external-v1';target.mkdir(parents=True,exist_ok=True)
    direct=a.transport=='direct-socks'
    health=network_health(direct_socks=True) if direct else network_health()
    (output/'network-health.json').write_text(json.dumps(health,indent=2))
    config={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'manifest_sha256':sha256_file(manifest),'target':str(target),'storage':storage,'transport':a.transport}
    (output/'config.json').write_text(json.dumps(config,indent=2));complete=[]
    with (nullcontext('socks5h://127.0.0.1:1080') if direct else http_relay()) as proxy:
        os.environ.update(HTTPS_PROXY=proxy,HTTP_PROXY=proxy,ALL_PROXY='socks5h://127.0.0.1:1080')
        for resource in spec['assets']:
            path=target/resource['filename']
            # Small dictionaries already present in the validated official
            # local model cache need not traverse the network again.
            candidates=[Path(name)/resource['filename'] for name in ['models/geneformer-cancer104m','models/geneformer-v2-104m-cancer','models/geneformer-v2-316m']]
            for source in candidates:
                if not path.exists() and source.is_file() and source.stat().st_size==resource['size'] and sha256_file(source)==resource['sha256']:
                    import shutil
                    temporary=path.with_name(path.name+'.verified-copy');shutil.copyfile(source,temporary)
                    if sha256_file(temporary)!=resource['sha256']:raise ValueError('Copy SHA mismatch')
                    temporary.replace(path)
            options={'proxy_url':proxy,'http1_only':True} if direct else {}
            download_file(resource['url'],path,resource['size'],resource['sha256'],chunk_bytes=a.chunk_bytes,
                          fetch=partial(curl_chunk,max_time=a.range_seconds,retries=a.range_retries,**options))
            complete.append(resource['filename']);(output/'progress.json').write_text(json.dumps({'complete_assets':complete,'target':str(target)}))
    (output/'completed.json').write_text(json.dumps({**config,'complete':True,'assets':spec['assets'],'artifacts':{name:{'size':(output/name).stat().st_size,'sha256':sha256_file(output/name)} for name in ['config.json','network-health.json','progress.json']}},indent=2))


if __name__=='__main__':main()
