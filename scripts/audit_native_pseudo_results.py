"""Slurm-only independent complete native-pseudo predictions and small audit evidence."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    started=perf_counter();p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submission-receipt',type=Path,required=True);p.add_argument('--storage-root',type=Path,required=True)
    p.add_argument('--plan',type=Path,default=Path('configs/native-pseudo-results-audit-v1.json'))
    p.add_argument('--run-id',required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Full source hashing and actual prediction replay require Slurm')
    if args.device=='cuda':
        import torch
        if torch.cuda.device_count()!=1:p.error('Exactly one allocated GPU required for explicit CUDA replay')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.evaluation.native_pseudo_results import audit_native_pseudo_results
    plan=json.loads(args.plan.read_text())
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'audited-results',args.run_id,estimated_output_bytes=plan['maximum_payload_bytes'])
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'plan':plan,
        'plan_sha256':sha256_file(args.plan),'submission_receipt':str(args.submission_receipt),'submission_sha256':sha256_file(args.submission_receipt),
        'persistent_storage':storage,'device':args.device,'scope':plan['scope']}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    bundle=audit_native_pseudo_results(args.submission_receipt,output,plan,persistent_reserve=storage['reserve_bytes'],device=args.device)
    done={**config,'config_sha256':sha256_file(output/'config.json'),'bundle':bundle,'seconds':perf_counter()-started,
          'complete_deployment_backup':False,'independent_numeric_replay_verified':True}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
