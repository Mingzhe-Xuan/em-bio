"""Slurm-only LARRY predictive-mask task inventory; no RNA or model fitting."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/lineage-predictive-audit-v1.json'))
    parser.add_argument('--inputs',type=Path,required=True);parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--run-id',required=True);parser.add_argument('--expected-source',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual predictive audit requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import numpy as np
    import pandas as pd
    from scipy.io import mmread
    from audit import build_count_tasks
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started=perf_counter();plan=json.loads(args.plan.read_text())
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'lineage-predictive-audit',args.run_id,
        estimated_output_bytes=32*1024**2,scratch_bytes=128*1024**2)
    if args.inputs.is_symlink() or not args.inputs.resolve().is_relative_to(args.storage_root.resolve()/'datasets'):raise ValueError('Owned exact input dataset directory required')
    source=json.loads(Path(plan['source_protocol']).read_text())['sources'][plan['source']];assets={}
    for asset in source['assets']:
        path=args.inputs/asset['name']
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=asset['size']:raise ValueError('Pinned source size/path required')
        digest=sha256_file(path)
        if digest!=plan['input_sha256'][asset['name']]:raise ValueError('Previously adopted exact input SHA required')
        assets[asset['name']]={'size':path.stat().st_size,'sha256':digest,'url':asset['url']}
    (output/'source-assets.json').write_text(json.dumps(assets,indent=2))
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
        'protocol_sha256':sha256_file(args.plan),'storage':storage,'versions':{p:version(p) for p in ('numpy','scipy','pandas')},
        'RNA_read':False,'fit_attempted':False,'foundation_model_comparison':False}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    matrix=mmread(args.inputs/'clone.mtx.gz').tocsr();metadata=pd.read_csv(args.inputs/'metadata.txt.gz',sep='\t')
    tasks=build_count_tasks(matrix,metadata,plan)
    for task in tasks:np.savez_compressed(output/(task['meta']['task_id']+'.npz'),**task['arrays'])
    audit={'rows':matrix.shape[0],'clone_columns':matrix.shape[1],'task_count':len(tasks),'tasks':[t['meta'] for t in tasks],
        'unassigned_library_rows':int(sum(not any(re.search(rule['regex'],str(library)) for rule in plan['cohort_rules']) for library in metadata['Library'])),
        'global_clone_folds_shared_across_tasks':True,'RNA_read':False,'fit_attempted':False,'physical_parameter_identification':False}
    (output/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
    complete={**record,'complete':True,'seconds':perf_counter()-started,
        'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(complete,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'tasks':len(tasks),'seconds':complete['seconds']}),flush=True)


if __name__=='__main__':main()
