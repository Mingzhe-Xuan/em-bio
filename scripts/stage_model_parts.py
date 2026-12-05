"""Slurm-only verified reuse of complete model parts in an independent cache."""
import argparse
import json
import os
from pathlib import Path
import shutil
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-directory',type=Path,required=True)
    parser.add_argument('--destination-directory',type=Path,required=True)
    parser.add_argument('--asset-manifest',type=Path,required=True)
    parser.add_argument('--recovery-plan',type=Path,help='Optional fixed cancer-resource durable reservation')
    parser.add_argument('--run-id',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Real model-part hash/copy requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):parser.error('Basename run ID required')
    from emfm.data.download import sha256_file
    from emfm.data.resource_parts import stage_verified_parts
    assets=json.loads(args.asset_manifest.read_text())['assets']
    weights=[a for a in assets if a['filename']=='model.safetensors']
    if len(weights)!=1:raise ValueError('One exact publisher model asset required')
    if not args.destination_directory.parent.is_dir():raise ValueError('Explicit pre-reserved destination parent required')
    if shutil.disk_usage(args.destination_directory.parent).free<2*weights[0]['size']+64*2**20:
        raise ValueError('Destination filesystem must retain space for full parts, model and64MiB scratch')
    budget=None
    if args.recovery_plan:
        from emfm.data.resource_budget import cancer_recovery_budget
        recovery=json.loads(args.recovery_plan.read_text())
        if (Path(recovery['asset_manifest']).resolve()!=args.asset_manifest.resolve()
                or Path(recovery['parts_directory']).resolve()!=args.destination_directory.resolve()):
            raise ValueError('Recovery reservation must bind exact source manifest and destination')
        budget=cancer_recovery_budget(recovery,weights[0],shutil.disk_usage(args.destination_directory.parent).free)
    output=Path('runs/resource-staging')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    started=perf_counter();config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'source_directory':str(args.source_directory),'destination_directory':str(args.destination_directory),
        'recovery_budget':budget,'recovery_plan_sha256':sha256_file(args.recovery_plan) if args.recovery_plan else None,
        'asset_manifest_sha256':sha256_file(args.asset_manifest),'scope':'Verified resource parts only; no full model adoption or inference'}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    result=stage_verified_parts(args.source_directory,args.destination_directory,weights[0])
    done={**config,**result,'config_sha256':sha256_file(output/'config.json'),'seconds':perf_counter()-started,
        'destination_manifest_sha256':sha256_file(args.destination_directory/'manifest.json')}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
