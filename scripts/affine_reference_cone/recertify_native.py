"""Slurm replay of unchanged native fit points with a sharper proven dual bound."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['cellbench','gse220605'],required=True)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-affine-recertification-v1.json'))
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--expected-source',required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Real frozen-point recertification requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import gzip
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.original_mixture_tasks import original_mixture_tasks
    from emfm.data.independent_task import load_independent_cache
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    from emfm.evaluation.affine_reference_cone.recertification import replay_native_certificates
    root=validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text());requirement=plan['parents'][args.dataset]
    if any(Path(requirement[k]).name!=requirement[k] or requirement[k] in ('.','..') for k in ['category','run_id']):raise ValueError('Relative scientific parent identity required')
    parent=root/'runs'/requirement['category']/requirement['run_id'];status_path=Path('logs/job-'+requirement['job_id']+'-status.json')
    if parent.is_symlink() or sha256_file(parent/'completed.json')!=requirement['manifest_sha256'] or sha256_file(status_path)!=requirement['status_sha256']:raise ValueError('Frozen successful native parent required')
    manifest=json.loads((parent/'completed.json').read_text());terminal=json.loads(status_path.read_text())
    if (not manifest['complete'] or terminal['exit_code']!=0 or manifest['source_commit']!=terminal['source_commit'] or terminal['source_commit']!=requirement['source_commit']
        or manifest['job_id']!=terminal['job_id'] or terminal['job_id']!=requirement['job_id']):raise ValueError('Exact successful native source required')
    for name,info in manifest['artifacts'].items():
        path=parent/name
        if Path(name).name!=name or path.is_symlink() or path.stat().st_size!=info['size'] or sha256_file(path)!=info['sha256']:raise ValueError('Every frozen parent artifact SHA required')
    tasks,original,original_path,metadata=original_mixture_tasks(args.dataset);groups={}
    if args.dataset=='cellbench':
        for platform in original['platforms']:
            with gzip.open(Path(original['cache_directory'])/platform/'metadata.jsonl.gz','rt',encoding='utf-8') as f:records=[json.loads(line) for line in f]
            if [v['cell_id'] for v in records]!=next(t for t in tasks if t['source']==platform)['ids'].tolist():raise ValueError('Original source record order required')
            groups[platform]=np.asarray([format(float(r['source_metadata']['mRNA_amount']),'.8g') for r in records])
    else:
        data,_,_=load_independent_cache(original)
        if not np.array_equal(data['sample_ids'],tasks[0]['ids']):raise ValueError('Original GSE source record order required')
        groups[args.dataset]=data['repeats'].astype(str)
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-affine-recertification',args.run_id,estimated_output_bytes=16*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,'protocol_sha256':sha256_file(args.plan),
        'dataset':args.dataset,'parent_protocol_sha256':sha256_file(original_path),'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    summary=replay_native_certificates(tasks,args.dataset,metadata,groups,parent,output,tolerance=plan['score_tolerance'])
    done={**record,'complete':True,'artifacts':{q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps({'complete':True,'output':str(output),'certified_points':summary['certified_points'],'new_fits':0}),flush=True)


if __name__=='__main__':main()
