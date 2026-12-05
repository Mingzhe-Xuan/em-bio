"""Slurm-only full evidence for the original six-fold partial-gate feasibility screen."""
import argparse
import json
import os
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submission-receipt',type=Path,required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--durable-budget',type=Path,default=Path('configs/durable-output-phase-v1.json'));args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real bulk evidence packaging requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Safe basename run ID required')
    from emfm.data.download import sha256_file
    from emfm.data.resource_budget import bounded_output_reservation
    from emfm.infrastructure.partial_gate_evidence import bundle_partial_gate_evidence
    plan=json.loads(args.durable_budget.read_text())
    budget=bounded_output_reservation(plan,'partial-gate-screen',0,shutil.disk_usage('.').free)
    output=Path('runs/evidence')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'submission_receipt':str(args.submission_receipt),'submission_sha256':sha256_file(args.submission_receipt),
            'durable_output_budget':budget,'durable_budget_sha256':sha256_file(args.durable_budget)}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    bundle=bundle_partial_gate_evidence(args.submission_receipt,output/'full-evidence.zip',
        persistent_reserve=budget['reserve_bytes'],maximum_payload_bytes=plan['maximum_single_output_bytes'])
    done={**config,'config_sha256':sha256_file(output/'config.json'),'bundle':bundle,
          'artifacts':{'full-evidence.zip':{'size':bundle['size'],'sha256':bundle['sha256']}}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
