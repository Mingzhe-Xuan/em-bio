"""Run one immutable manuscript build in a separately identified Slurm step."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True)
    parser.add_argument('--parent',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    job=os.environ['SLURM_JOB_ID'];step=os.environ['SLURM_STEP_ID']
    assert job.isdigit() and step.isdigit()
    build_id=job+'.'+step
    assert len(args.source)==40 and all(c in '0123456789abcdef' for c in args.source)
    repository=Path('/home/xmz/projects/em-bio')
    receipt=repository/'logs'/('iclr-revision-step-'+build_id+'-status.json')
    assert not receipt.exists()
    started=datetime.now(timezone.utc).isoformat()
    exit_code=1
    try:
        with tempfile.TemporaryDirectory(prefix='iclr-revision-'+build_id+'-',dir='/data/users/xmz/em-bio/cache/external-source-snapshots') as temporary:
            folder=Path(temporary);archive=folder/'source.tar'
            with archive.open('wb') as stream:
                subprocess.run(['git','archive','--format=tar',args.source],cwd=repository,stdout=stream,check=True)
            code=folder/'source';code.mkdir()
            with tarfile.open(archive) as packed:
                for member in packed.getmembers():
                    assert not member.issym() and not member.islnk()
                    assert (code/member.name).resolve().is_relative_to(code.resolve())
                packed.extractall(code)
            env=os.environ.copy()
            env.update(EMFM_JOB_SOURCE_COMMIT=args.source,PYTHONPATH=str(code/'src'))
            for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
                env[key]='1'
            for key in ['ALL_PROXY','HTTP_PROXY','HTTPS_PROXY','all_proxy','http_proxy','https_proxy']:
                env.pop(key,None)
            result=subprocess.run([str(Path(os.sys.executable)),str(code/'scripts/paper_drafts/revise_iclr.py'),
                                   '--parent',args.parent,'--output',args.output],cwd=repository,env=env)
            exit_code=result.returncode
    finally:
        receipt.write_text(json.dumps({'job_id':build_id,'allocation_job_id':job,'step_id':step,
            'source_commit':args.source,'exit_code':exit_code,'started_at':started,
            'finished_at':datetime.now(timezone.utc).isoformat(),'output':args.output},indent=2)+'\n')
    raise SystemExit(exit_code)


if __name__=='__main__':
    main()
