"""Slurm-only bounded official-HTTP completion of the fixed cancer-model part cache."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import shutil
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
    p.add_argument('--workers',type=int,choices=(1,2,4),default=1);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real HTTP resource recovery requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    from emfm.data.download import sha256_file,curl_chunk
    from emfm.data.resource_budget import cancer_recovery_budget
    from emfm.data.resource_http import download_missing_parts
    from download_model_assets import probe_loopback_proxy
    started=perf_counter();path=Path('configs/geneformer-cancer-recovery-v1.json');plan=json.loads(path.read_text())
    manifest=Path(plan['asset_manifest']);asset=next(a for a in json.loads(manifest.read_text())['assets'] if a['filename']=='model.safetensors')
    budget=cancer_recovery_budget(plan,asset,shutil.disk_usage('.').free)
    health=probe_loopback_proxy('socks5h://127.0.0.1:1080')
    output=Path('runs/resource-staging')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'recovery_plan_sha256':sha256_file(path),'publisher_manifest_sha256':sha256_file(manifest),
        'parts_manifest_sha256':sha256_file(Path(plan['parts_directory'])/'manifest.json'),
        'budget':budget,'proxy_health':health,'workers':args.workers,'range_max_seconds':40,'request_retries':0,
        'per_request_rate_limit':'256K',
        'scope':'Resource bytes only, no whole model adoption or inference'}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    result=download_missing_parts(plan['parts_directory'],asset,
        partial(curl_chunk,proxy_url='socks5h://127.0.0.1:1080',max_time=40,retries=0,limit_rate='256K'),workers=args.workers)
    done={**config,**result,'config_sha256':sha256_file(output/'config.json'),'seconds':perf_counter()-started}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
