"""Slurm-only source/input contract check of genuine nominal two-cell libraries."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/physical-cell-pool-source-v1.json'))
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--rscript',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Real biological input processing requires Slurm')
    if os.environ['EMFM_JOB_SOURCE_COMMIT']!=args.expected_source:
        raise ValueError('Exact submitted source commit required')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started=perf_counter();plan=json.loads(args.plan.read_text())
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'physical-cell-pool-audit',args.run_id,
                            estimated_output_bytes=4*1024**2,scratch_bytes=256*1024**2)
    config={'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'protocol':plan,'protocol_sha256':sha256_file(args.plan),'inputs':str(args.inputs),
            'rscript':str(args.rscript),'storage':storage}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    assets={}
    for entry in plan['assets']:
        path=args.inputs/entry['name']
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=entry['size']:
            raise ValueError('Exact pinned author asset size and unlinked file required: '+entry['name'])
        assets[entry['name']]={'size':path.stat().st_size,'sha256':sha256_file(path),
                               'pinned_url':plan['raw_base_url']+entry['path']}
    (output/'source-assets.json').write_text(json.dumps(assets,indent=2))
    script=Path(__file__).resolve().with_name('audit.R')
    result=subprocess.run([str(args.rscript),str(script),str(args.inputs),str(output)],
                           capture_output=True,text=True,timeout=600)
    (output/'r-stdout.txt').write_text(result.stdout)
    (output/'r-stderr.txt').write_text(result.stderr)
    if result.returncode:raise RuntimeError('Base R input audit failed; retained stdout/stderr, return='+str(result.returncode))
    artifacts={p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)}
               for p in output.iterdir() if p.is_file()}
    completed={**config,'artifacts':artifacts,'seconds':perf_counter()-started,
                'all_nominal_wells_retained':True,'input_contract_audit_only':True,
                'actual_occupancy_independently_verified':False,'cell_fraction_ground_truth_established':False}
    (output/'completed.json').write_text(json.dumps(completed,indent=2))
    print(json.dumps({'output':str(output),'complete':True,'seconds':completed['seconds']}),flush=True)


if __name__=='__main__':main()
