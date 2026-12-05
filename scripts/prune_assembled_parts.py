"""Slurm-only removal of model parts superseded by a verified formal publisher model."""
import argparse
import json
import os
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--backup-proof-json',required=True);p.add_argument('--run-id',required=True)
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real full-model/part hashing and pruning require Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Safe basename run ID required')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.resource_pruning import prune_assembled_parts
    plan=json.loads(args.plan.read_text());manifest=json.loads(Path(plan['asset_manifest']).read_text())
    assets=[a for a in manifest['assets'] if a['filename']=='model.safetensors']
    if len(assets)!=1:raise ValueError('Exactly one pinned publisher weight asset required')
    asset=assets[0];proof=json.loads(args.backup_proof_json)
    output=Path('runs/resource-staging')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'plan':plan,'plan_sha256':sha256_file(args.plan),'asset_manifest_sha256':sha256_file(plan['asset_manifest']),
            'local_backup_proof':proof,'free_before_bytes':shutil.disk_usage('.').free}
    (output/'config.json').write_text(json.dumps(config,indent=2));results=[]
    for index,item in enumerate(plan['directories']):
        name='verified-before-unlink-'+str(index)+'.json'
        def preflight(record):
            with (output/name).open('x') as f:json.dump(record,f,indent=2);f.flush();os.fsync(f.fileno())
        results.append(prune_assembled_parts(Path.cwd(),item['path'],plan['model'],asset,proof,preflight,
                                            require_complete=item['require_complete']))
    done={**config,'config_sha256':sha256_file(output/'config.json'),'results':results,
          'free_after_bytes':shutil.disk_usage('.').free,
          'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.glob('verified-before-unlink-*.json')}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
