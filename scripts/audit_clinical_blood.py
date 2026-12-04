"""Verify and inspect public real blood resources in Slurm without modeling."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('configs/clinical-blood-source-v1.json'))
    p.add_argument('--directory',type=Path,default=Path('data/clinical-blood'))
    p.add_argument('--rscript',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--network-mode',choices=('direct','loopback-socks'),default='direct')
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real resources and inspections require Slurm')
    if args.directory.is_absolute() or '..' in args.directory.parts or args.directory.parts[:1]!=('data',):p.error('Task data directory required')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    from emfm.data.download import download_file,curl_chunk,sha256_file
    from emfm.data.clinical_blood_audit import inspect_resource,summarize_clinical_inspections
    spec=json.loads(args.manifest.read_text());started=perf_counter();assets=spec['assets']
    if len({a['filename'] for a in assets})!=len(assets):raise ValueError('Unique assets required')
    if args.network_mode=='loopback-socks':
        import importlib.util
        module_spec=importlib.util.spec_from_file_location('model_asset_network_probe',Path(__file__).with_name('download_model_assets.py'))
        module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
        module.probe_loopback_proxy('socks5h://127.0.0.1:1080')
    for asset in assets:
        if Path(asset['filename']).name!=asset['filename'] or asset['url']!='https://ndownloader.figshare.com/files/'+str(asset['file_id']):
            raise ValueError('Fixed immutable public Figshare file required')
        download_file(asset['url'],args.directory/asset['filename'],asset['size'],asset['sha256'],
            expected_md5=asset['publisher_md5'],chunk_bytes=2**20,
            fetch=partial(curl_chunk,direct=args.network_mode=='direct',proxy_url='socks5h://127.0.0.1:1080' if args.network_mode=='loopback-socks' else None),
            progress=lambda value:print(value,flush=True))
        print('clinical_resource_verified='+asset['filename'],flush=True)
    output=Path('runs/data-audits')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'manifest_sha256':sha256_file(args.manifest),'rscript':str(args.rscript),'network_mode':args.network_mode,
        'source_resources':assets,'scope':'Real blood resource inspection only, not model fitting or donor-independent evaluation.'}
    (output/'config.json').write_text(json.dumps(config,indent=2));items={}
    for asset in assets:
        items[asset['filename']]=inspect_resource(args.directory/asset['filename'],args.rscript,output/'inspection'/asset['filename'])
        print('clinical_resource_inspected='+asset['filename'],flush=True)
    report=summarize_clinical_inspections(items);(output/'audit.json').write_text(json.dumps(report,indent=2))
    artifacts={p.relative_to(output).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.rglob('*') if p.is_file() and p.name!='config.json'}
    done={**config,'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'seconds':perf_counter()-started,
          'benchmark_frozen':False,'donor_grouping_verified':False}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
