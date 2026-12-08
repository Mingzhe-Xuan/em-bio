"""Slurm-only source count programs on original CellBench/GSE folds."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['cellbench','gse220605'],required=True)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-count-supported-programs-v1.json'))
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--expected-source',required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Real native cone fitting requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import gzip
    import numpy as np
    from emfm.data.original_mixture_tasks import original_mixture_tasks
    from emfm.data.independent_task import load_independent_cache
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    from emfm.evaluation.count_supported_programs.native import run_native_count_programs
    validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text());tasks,parent,parent_path,metadata=original_mixture_tasks(args.dataset)
    groups={}
    if args.dataset=='cellbench':
        for platform in parent['platforms']:
            with gzip.open(Path(parent['cache_directory'])/platform/'metadata.jsonl.gz','rt',encoding='utf-8') as stream:records=[json.loads(line) for line in stream]
            selected=next(t for t in tasks if t['source']==platform)
            if [r['cell_id'] for r in records]!=selected['ids'].tolist():raise ValueError('Exact original CellBench record order required')
            groups[platform]=np.asarray([format(float(r['source_metadata']['mRNA_amount']),'.8g') for r in records])
    else:
        data,_,_=load_independent_cache(parent)
        if not np.array_equal(data['sample_ids'],tasks[0]['ids']):raise ValueError('Exact original GSE record order required')
        groups[args.dataset]=data['repeats'].astype(str)
    category='deconvolution-source-unit-programs-native' if plan.get('source_evidence_policy') or plan.get('count_program_model') else 'deconvolution-count-supported-programs-native'
    if plan.get('program_capacity'):category='deconvolution-program-capacity-native'
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,category,args.run_id,estimated_output_bytes=128*2**20,scratch_bytes=512*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,'protocol_sha256':sha256_file(args.plan),
        'dataset':args.dataset,'parent_protocol_sha256':sha256_file(parent_path),'original_source':metadata['source'],'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    summary=run_native_count_programs(tasks,args.dataset,metadata,plan,output,reference_groups=groups)
    done={**record,'complete':True,'artifacts':{q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}}
    (output/'completed.json').write_text(json.dumps(done,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'unique_cases':summary['unique_count_cases'],'seconds':summary['seconds']}),flush=True)


if __name__=='__main__':main()
