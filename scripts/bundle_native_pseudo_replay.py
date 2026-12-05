"""Slurm-only complete prediction replay package for one original native pseudo-supervision task."""
import argparse
import json
import os
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submission-receipt',type=Path,required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--durable-budget',type=Path,default=Path('configs/durable-output-phase-v1.json'))
    p.add_argument('--storage-root',type=Path);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Actual source verification and bulk packaging require Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Safe basename run ID required')
    from emfm.data.download import sha256_file
    from emfm.data.resource_budget import bounded_output_reservation
    from emfm.infrastructure.native_pseudo_replay import bundle_native_pseudo_replay
    plan=json.loads(args.durable_budget.read_text())
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    filesystem=validated_persistent_root(Path.cwd(),args.storage_root) if args.storage_root else Path('.')
    budget=bounded_output_reservation(plan,'pseudomixture-evidence',0,shutil.disk_usage(filesystem).free)
    storage=None
    if args.storage_root:
        output,storage=persistent_task_output(Path.cwd(),args.storage_root,'evidence',args.run_id,estimated_output_bytes=0)
        budget['reserve_bytes']=max(budget['reserve_bytes'],storage['reserve_bytes'])
        budget['required_free_bytes']=max(budget['required_free_bytes'],storage['required_free_bytes'])
    else:
        output=Path('runs/evidence')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'submission_receipt':str(args.submission_receipt),'submission_sha256':sha256_file(args.submission_receipt),
            'evidence_kind':'single-native-pseudo-deployment-replay','all_producer_bytes_copied':False,
            'durable_output_budget':budget,'durable_budget_sha256':sha256_file(args.durable_budget),'persistent_storage':storage}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    bundle=bundle_native_pseudo_replay(args.submission_receipt,output/'replay-evidence.zip',
        persistent_reserve=budget['reserve_bytes'],maximum_payload_bytes=plan['maximum_single_output_bytes'])
    done={**config,'config_sha256':sha256_file(output/'config.json'),'bundle':bundle,
          'artifacts':{f.name:{'size':f.stat().st_size,'sha256':sha256_file(f)} for f in output.iterdir() if f.is_file() and f.name!='config.json'}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
