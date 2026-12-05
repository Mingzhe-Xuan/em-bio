"""Slurm-only full clinical baseline/count-cache replay archive."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submission-receipt',type=Path,required=True);p.add_argument('--storage-root',type=Path,required=True)
    p.add_argument('--run-id',required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Full clinical source validation and packaging require Slurm')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.infrastructure.clinical_evidence import bundle_clinical_classical
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'evidence',args.run_id,estimated_output_bytes=0)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'submission_receipt':str(args.submission_receipt),'submission_sha256':sha256_file(args.submission_receipt),
            'persistent_storage':storage,'evidence_kind':'complete-original-clinical-classical-input-replay'}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    bundle=bundle_clinical_classical(args.submission_receipt,output/'clinical-evidence.zip',persistent_reserve=storage['reserve_bytes'])
    complete={**config,'config_sha256':sha256_file(output/'config.json'),'bundle':bundle}
    (output/'completed.json').write_text(json.dumps(complete,indent=2));print(json.dumps(complete),flush=True)


if __name__=='__main__':main()
