"""Validate all four full platform-stress runs and package their artifacts in Slurm."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission-receipt',type=Path,required=True);parser.add_argument('--run-id',required=True)
    parser.add_argument('--shared-memory-output',action='store_true');args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Full real artifact validation/packaging requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):parser.error('Safe basename run ID required')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.audit_workspace import shared_task_output
    from emfm.infrastructure.evidence import bundle_platform_evidence
    started=perf_counter()
    output=(shared_task_output(Path.cwd(),args.run_id,'evidence') if args.shared_memory_output
        else Path('runs/evidence')/args.run_id)
    output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'submission_receipt':str(args.submission_receipt),'submission_sha256':sha256_file(args.submission_receipt),
        'output_directory':str(output.resolve()),'ephemeral_output':args.shared_memory_output,
        'node':os.environ.get('SLURMD_NODENAME') or os.environ.get('SLURM_JOB_NODELIST')}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    bundle=bundle_platform_evidence(args.submission_receipt,output/'full-evidence.zip',
        persistent_reserve=0 if args.shared_memory_output else 8*1024**3)
    done={**config,'config_sha256':sha256_file(output/'config.json'),'bundle':bundle,'seconds':perf_counter()-started,
        'artifacts':{'full-evidence.zip':{'size':bundle['size'],'sha256':bundle['sha256']}}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
