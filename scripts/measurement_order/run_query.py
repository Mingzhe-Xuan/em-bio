"""Slurm-only original native query comparisons, with no new calibration data."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['cellbench','gse220605'], required=True)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-measurement-order-query-v1.json'))
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--expected-source',required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=args.expected_source:
        p.error('Actual query comparisons require Slurm and the exact committed source')
    import subprocess
    from emfm.data.download import sha256_file
    from emfm.data.original_mixture_tasks import original_mixture_tasks
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    from emfm.evaluation.measurement_order.query import run_queries
    plan=json.loads(args.plan.read_text());tasks,parent,parent_path,metadata=original_mixture_tasks(args.dataset)
    old=subprocess.check_output(['git','show',plan['original_protocol_commit']+':'+str(parent_path).replace('\\','/')])
    if json.loads(old)!=parent:raise ValueError('Exact original native roles/genes/labels/budget required')
    validated_persistent_root(Path.cwd(),args.storage_root)
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-measurement-order-query',args.run_id,estimated_output_bytes=32*2**20,scratch_bytes=128*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,'protocol_sha256':sha256_file(args.plan),'storage':storage,'dataset':args.dataset,'parent_protocol_sha256':sha256_file(parent_path)}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    summary=run_queries(tasks,args.dataset,metadata,plan,output)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'complete':True,'output':str(output),'metrics':summary['metrics']}),flush=True)


if __name__=='__main__':main()
