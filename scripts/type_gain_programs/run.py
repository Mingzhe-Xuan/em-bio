"""Slurm-only source gain feasibility on original frozen biological count programs."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-type-gain-source-v1.json'))
    for name in ['raw','baseline','kang','baron','pancreas','profile','coherent','program','count']:
        p.add_argument('--'+name+'-input',type=Path,required=True);p.add_argument('--'+name+'-status',type=Path,required=True)
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--expected-source',required=True)
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Actual source gain fitting requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    from emfm.evaluation.type_gain_programs.replay import validated_parent,load_biological_cases
    from emfm.evaluation.type_gain_programs.study import run_biological
    root=validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text())
    parent=validated_parent(args.count_input,args.count_status,plan['count_partition_parents']['kang-baron'],root)
    cases=load_biological_cases(args,plan,root)
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-type-gain-source',args.run_id,estimated_output_bytes=16*2**20,scratch_bytes=128*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
            'protocol_sha256':sha256_file(args.plan),'count_parent_source':parent['source_commit'],'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    summary=run_biological(cases,args.count_input,plan,output)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'complete':True,'output':str(output),'new_query_fits':summary['new_query_fits']}),flush=True)


if __name__=='__main__':main()
