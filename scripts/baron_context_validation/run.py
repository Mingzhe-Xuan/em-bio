"""Slurm-only first frozen independent unpaired deconvolution validation."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/deconvolution-baron-context-validation-v1.json'))
    for prefix in ['baron','validation']:
        parser.add_argument('--'+prefix+'-input',type=Path,required=True);parser.add_argument('--'+prefix+'-status',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True);parser.add_argument('--run-id',required=True);parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual independent validation requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import pandas as pd
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.evaluation.baron_context_validation import run_baron_context_validation
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text())
    for name,requirement in plan['parents'].items():
        path=getattr(args,name+'_input');status=getattr(args,name+'_status')
        if path.is_symlink() or not path.resolve().is_relative_to(root/'runs'/requirement['category']) or status.is_symlink():raise ValueError('Owned nonsymlink parent required')
        if sha256_file(path/'completed.json')!=requirement['manifest_sha256'] or sha256_file(status)!=requirement['status_sha256']:raise ValueError('Frozen parent/status SHA required')
        record=json.loads((path/'completed.json').read_text());terminal=json.loads(status.read_text())
        if (not record['complete'] or terminal['exit_code']!=0 or record['job_id']!=terminal['job_id'] or record['source_commit']!=terminal['source_commit']
                or record['source_commit']!=requirement['source_commit'] or record['protocol_sha256']!=sha256_file(Path(requirement['protocol']))):raise ValueError('Independent successful parent source/protocol required')
        for filename,info in record['artifacts'].items():
            p=path/filename
            if Path(filename).name!=filename or p.is_symlink() or p.stat().st_size!=info['size'] or sha256_file(p)!=info['sha256']:raise ValueError('Complete parent artifact SHA required')
    previous=json.loads((args.validation_input/'summary.json').read_text())
    if not next(r for r in previous['exploratory_gates'] if r['primary'])['passes_exploratory_gate']:raise ValueError('Strict discovery controls must pass before independent validation')
    audit=json.loads((args.baron_input/'audit.json').read_text())
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-baron-context-validation',args.run_id,estimated_output_bytes=64*2**20,scratch_bytes=128*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,'protocol_sha256':sha256_file(args.plan),'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    counts=sparse.load_npz(args.baron_input/'counts-cells-by-genes.npz');metadata=pd.read_csv(args.baron_input/'metadata.csv.gz')
    summary=run_baron_context_validation(counts,metadata,plan,audit,output)
    completed={**record,'complete':True,'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'actual_fits':summary['actual_fits'],'seconds':summary['seconds']}),flush=True)


if __name__=='__main__':main()
