"""Inspect frozen failed native traces under Slurm without refitting or scoring."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--storage-root',type=Path,required=True)
    p.add_argument('--run-id',required=True);p.add_argument('--expected-source',required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Real native numerical diagnosis requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import gzip
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    from emfm.evaluation.affine_reference_cone.diagnostic import inspect_native_trace
    root=validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text())
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-affine-numerical-diagnostic',args.run_id,estimated_output_bytes=4*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,'protocol_sha256':sha256_file(args.plan),'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2));summaries=[]
    for parent in plan['parents']:
        if any(Path(parent[k]).name!=parent[k] or parent[k] in ('.','..') for k in ['category','run_id','status','receipt']):raise ValueError('Relative scientific parent identities required')
        folder=root/'runs'/parent['category']/parent['run_id']
        if folder.is_symlink() or not folder.resolve().is_relative_to(root/'runs'):raise ValueError('Owned original result parent required')
        for name,info in parent['files'].items():
            if Path(name).name!=name or info['location'] not in ('result','log'):raise ValueError('Flat artifact identity required')
            path=(Path('logs') if info['location']=='log' else folder)/name
            if path.is_symlink() or path.stat().st_size!=info['size'] or sha256_file(path)!=info['sha256']:raise ValueError('Exact trace/config/status/receipt SHA required')
        cfg=json.loads((folder/'config.json').read_text());status=json.loads((Path('logs')/parent['status']).read_text());receipt=json.loads((Path('logs')/parent['receipt']).read_text())
        if (status['exit_code']!=parent['exit_code'] or cfg['source_commit']!=status['source_commit'] or status['source_commit']!=receipt['source']
            or status['source_commit']!=parent['source_commit'] or cfg['job_id']!=status['job_id'] or status['job_id']!=receipt['job_id'] or status['job_id']!=parent['job_id']):raise ValueError('Exact terminal parent identity required')
        with gzip.open(folder/'fit-traces.jsonl.gz','rt') as stream:summary=inspect_native_trace(json.loads(line) for line in stream)
        summaries.append({'parent':parent['label'],**summary});print(json.dumps({'diagnosed':parent['label'],'rows':summary['trace_rows'],'failed_cones':summary['failed_cone_rows']}),flush=True)
    (output/'summary.json').write_text(json.dumps({'parents':summaries,'new_fits':0,'target_truth_used':False},indent=2,allow_nan=False))
    done={**record,'complete':True,'artifacts':{q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps({'complete':True,'output':str(output)}),flush=True)


if __name__=='__main__':main()
