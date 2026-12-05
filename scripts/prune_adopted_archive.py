"""Slurm-only complete verification before removing one redundant transport ZIP."""
import argparse
import json
import os
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--backup-proof-json',required=True);p.add_argument('--run-id',required=True)
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real bulk archive validation and pruning require Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Safe basename run ID required')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.archive_pruning import prune_verified_archive
    plan=json.loads(args.plan.read_text());proof=json.loads(args.backup_proof_json)
    output=Path('runs/resource-staging')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'plan':plan,'plan_sha256':sha256_file(args.plan),'local_backup_proof':proof,'free_before_bytes':shutil.disk_usage('.').free}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    def preflight(record):
        with (output/'verified-before-unlink.json').open('x') as f:
            json.dump(record,f,indent=2);f.flush();os.fsync(f.fileno())
    result=prune_verified_archive(Path.cwd(),plan['archive'],plan['expected'],proof,preflight)
    done={**config,'config_sha256':sha256_file(output/'config.json'),'result':result,'free_after_bytes':shutil.disk_usage('.').free,
          'artifacts':{'verified-before-unlink.json':{'size':(output/'verified-before-unlink.json').stat().st_size,
                       'sha256':sha256_file(output/'verified-before-unlink.json')}}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
