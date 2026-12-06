"""Slurm-only immutable post-screen error and solver diagnostics."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--manifest-sha256',required=True)
    parser.add_argument('--producer-status',type=Path,required=True)
    parser.add_argument('--producer-status-sha256',required=True)
    parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual diagnostics require Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact source required')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    from emfm.evaluation.program_screen.diagnose import diagnose_predictions
    root=validated_persistent_root(Path.cwd(),args.storage_root)
    if args.input.is_symlink() or not args.input.resolve().is_relative_to(root/'runs'/'deconvolution-program-screen'):raise ValueError('Owned screen source required')
    manifest=args.input/'completed.json'
    if sha256_file(manifest)!=args.manifest_sha256 or sha256_file(args.producer_status)!=args.producer_status_sha256:raise ValueError('Exact complete producer/status hashes required')
    parent=json.loads(manifest.read_text());status=json.loads(args.producer_status.read_text())
    if not parent['complete'] or status['exit_code']!=0 or status['job_id']!=parent['job_id'] or status['source_commit']!=parent['source_commit']:raise ValueError('Independent successful producer required')
    for name,info in parent['artifacts'].items():
        p=args.input/name
        if Path(name).name!=name or p.is_symlink() or p.stat().st_size!=info['size'] or sha256_file(p)!=info['sha256']:raise ValueError('Every original screen artifact hash required')
    rows=[json.loads(line) for line in (args.input/'predictions.jsonl').read_text().splitlines()]
    fits=[json.loads(line) for line in (args.input/'fit-traces.jsonl').read_text().splitlines()]
    cohort=json.loads((args.input/'cohort.json').read_text())
    if (len(rows),len(fits),len({r['case_id'] for r in rows}))!=(192,160,16):raise ValueError('Full frozen screen denominators required')
    result=diagnose_predictions(rows,fits,cohort['retained_types'])
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-program-diagnostics',args.run_id,estimated_output_bytes=2*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'producer_manifest_sha256':args.manifest_sha256,'producer_status_sha256':args.producer_status_sha256,'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    (output/'diagnostics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    complete={**record,'complete':True,'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(complete,indent=2))
    print(json.dumps({'complete':True,'output':str(output),'cases':result['cases'],'actual_fits':result['actual_fits']}),flush=True)


if __name__=='__main__':main()
