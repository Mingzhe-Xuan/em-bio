"""Slurm-only full source/artifact verification and opaque pseudo-control package."""
import argparse
import json
import os
import shutil
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission-receipt',type=Path,required=True);parser.add_argument('--run-id',required=True)
    parser.add_argument('--shared-memory-output',action='store_true')
    parser.add_argument('--compression',choices=('stored','deflate'),default='stored')
    parser.add_argument('--durable-budget',type=Path);args=parser.parse_args()
    if args.shared_memory_output and args.durable_budget:parser.error('Choose exactly one output reservation mode')
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Real bulk evidence validation/packaging requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):parser.error('Safe basename run ID required')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.audit_workspace import shared_task_output
    from emfm.infrastructure.evidence import bundle_pseudomixture_evidence
    started=perf_counter();budget=None;maximum_payload=None;reserve=0 if args.shared_memory_output else 8*1024**3
    if args.durable_budget:
        from emfm.data.resource_budget import bounded_output_reservation
        plan=json.loads(args.durable_budget.read_text())
        budget=bounded_output_reservation(plan,'pseudomixture-evidence',0,shutil.disk_usage('.').free)
        reserve=budget['reserve_bytes'];maximum_payload=plan['maximum_single_output_bytes']
    output=(shared_task_output(Path.cwd(),args.run_id,'evidence') if args.shared_memory_output else Path('runs/evidence')/args.run_id)
    output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'submission_receipt':str(args.submission_receipt),'submission_sha256':sha256_file(args.submission_receipt),
        'output_directory':str(output.resolve()),'ephemeral_output':args.shared_memory_output,
        'compression':args.compression,
        'durable_output_budget':budget,'durable_budget_sha256':sha256_file(args.durable_budget) if args.durable_budget else None,
        'node':os.environ.get('SLURMD_NODENAME') or os.environ.get('SLURM_JOB_NODELIST')}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    bundle=bundle_pseudomixture_evidence(args.submission_receipt,output/'full-evidence.zip',
        persistent_reserve=reserve,maximum_payload_bytes=maximum_payload,compression=args.compression)
    done={**config,'config_sha256':sha256_file(output/'config.json'),'bundle':bundle,'seconds':perf_counter()-started,
        'artifacts':{'full-evidence.zip':{'size':bundle['size'],'sha256':bundle['sha256']}}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
