"""Download and audit original HADACA3 paired resources under Slurm, without fitting."""
import argparse
from functools import partial
import hashlib
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('configs/hadaca3-invitro-source-v1.json'))
    p.add_argument('--directory',type=Path,default=Path('data/hadaca3-invitro'))
    p.add_argument('--run-id',default='hadaca3_invitro_audit_20261204_v1')
    p.add_argument('--network-mode',choices=('direct','loopback-socks'),default='direct')
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real biological audit requires Slurm')
    if args.directory.is_absolute() or '..' in args.directory.parts or args.directory.parts[:1]!=('data',):p.error('Task data directory required')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    from emfm.data.download import download_file, curl_chunk, sha256_file
    from emfm.data.hadaca3 import audit_hadaca3
    started=perf_counter();spec=json.loads(args.manifest.read_text());assets=[]
    if args.network_mode=='loopback-socks':
        subprocess.run(['curl','--disable','--proxy','socks5h://127.0.0.1:1080','--noproxy','','--fail','--silent','--show-error',
                        '--head','--connect-timeout','10','--max-time','25','--output',os.devnull,'https://github.com/'],check=True,timeout=30)
    for asset in spec['assets']:
        if Path(asset['filename']).name!=asset['filename'] or not asset['url'].startswith('https://zenodo.org/api/records/19677979/files/'):
            raise ValueError('Fixed original Zenodo assets required')
        path=args.directory/asset['filename']
        download_file(asset['url'],path,asset['size'],asset['sha256'],expected_md5=asset['publisher_md5'],
                      fetch=partial(curl_chunk,direct=args.network_mode=='direct',
                                    proxy_url='socks5h://127.0.0.1:1080' if args.network_mode=='loopback-socks' else None),
                      chunk_bytes=2**20,progress=lambda value:print(value,flush=True))
        assets.append({**asset,'verified':True})
    result=audit_hadaca3(args.directory)
    output=Path('runs/data-audits')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    report=output/'audit.json';report.write_text(json.dumps(result,indent=2))
    done={'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
          'manifest_sha256':sha256_file(args.manifest),'network_mode':args.network_mode,'assets':assets,
          'seconds':perf_counter()-started,'artifacts':{'audit.json':{'size':report.stat().st_size,'sha256':sha256_file(report)}},
          'scope':result['scope'],'benchmark_frozen':False,'raw_count_provenance_verified':False}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
