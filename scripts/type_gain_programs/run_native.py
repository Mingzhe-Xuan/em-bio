"""Slurm-only source gain feasibility on all original native source geometries."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['cellbench','gse220605'],required=True)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-type-gain-source-v1.json'))
    for key in ['count-input','count-status','storage-root']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--run-id',required=True);p.add_argument('--expected-source',required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Actual native source gain fitting requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import gzip
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.original_mixture_tasks import original_mixture_tasks
    from emfm.data.independent_task import load_independent_cache
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    from emfm.evaluation.type_gain_programs.replay import validated_parent
    from emfm.evaluation.type_gain_programs.study import run_native
    root=validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text())
    prior=validated_parent(args.count_input,args.count_status,plan['count_partition_parents'][args.dataset],root)
    tasks,parent,parent_path,metadata=original_mixture_tasks(args.dataset)
    if prior['parent_protocol_sha256']!=sha256_file(parent_path):raise ValueError('Exact original native task protocol required')
    groups={}
    if args.dataset=='cellbench':
        for platform in parent['platforms']:
            with gzip.open(Path(parent['cache_directory'])/platform/'metadata.jsonl.gz','rt',encoding='utf-8') as f:records=[json.loads(line) for line in f]
            if [r['cell_id'] for r in records]!=next(t for t in tasks if t['source']==platform)['ids'].tolist():raise ValueError('Original record order required')
            groups[platform]=np.asarray([format(float(r['source_metadata']['mRNA_amount']),'.8g') for r in records])
    else:
        data,_,_=load_independent_cache(parent)
        if not np.array_equal(data['sample_ids'],tasks[0]['ids']):raise ValueError('Exact original GSE source axes required')
        groups[args.dataset]=data['repeats'].astype(str)
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-type-gain-source-native',args.run_id,estimated_output_bytes=16*2**20,scratch_bytes=128*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,'protocol_sha256':sha256_file(args.plan),
            'count_parent_source':prior['source_commit'],'dataset':args.dataset,'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2));summary=run_native(tasks,args.dataset,metadata,args.count_input,plan,output,reference_groups=groups)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'complete':True,'output':str(output),'new_query_fits':summary['new_query_fits']}),flush=True)


if __name__=='__main__':main()
