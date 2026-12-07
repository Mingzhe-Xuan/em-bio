"""Slurm-only frozen source-unit outcome diagnostics, with exact parent pins."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('parents-json','expected-source','storage-root','run-id'):p.add_argument('--'+key,required=True)
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Actual source-unit trace diagnostic requires Slurm')
    if os.environ['EMFM_JOB_SOURCE_COMMIT']!=args.expected_source:raise ValueError('Exact submitted source required')
    import gzip
    from emfm.data.download import sha256_file
    from emfm.evaluation.source_unit_programs.diagnostics import summarize
    from emfm.evaluation.program_screen.evaluate import write_json
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),Path(args.storage_root));parents=json.loads(args.parents_json);results=[]
    if not parents or len({r['label'] for r in parents})!=len(parents):raise ValueError('Unique explicit frozen parent labels required')
    for parent in parents:
        source=Path(parent['input']);status=Path(parent['status'])
        category='deconvolution-source-unit-programs'+('' if parent['dataset']=='kang-baron' else '-native')
        if source.is_symlink() or not source.resolve().is_relative_to(root/'runs'/category) or status.is_symlink():
            raise ValueError('Owned nonsymlink source-unit parent required')
        if sha256_file(source/'completed.json')!=parent['manifest_sha256'] or sha256_file(status)!=parent['status_sha256']:
            raise ValueError('Exact parent manifest and terminal hashes required')
        done=json.loads((source/'completed.json').read_text());terminal=json.loads(status.read_text())
        if (not done['complete'] or terminal['exit_code']!=0 or done['job_id']!=terminal['job_id']
                or done['source_commit']!=terminal['source_commit'] or done['source_commit']!=parent['source_commit']
                or done['protocol_sha256']!=sha256_file(Path(parent['protocol']))):
            raise ValueError('Successful exact parent source and protocol required')
        for name,info in done['artifacts'].items():
            q=source/name
            if (Path(name).name!=name or q.is_symlink() or q.stat().st_size!=info['size'] or sha256_file(q)!=info['sha256']):
                raise ValueError('Full original parent artifact integrity required')
        with gzip.open(source/'source-validation.jsonl.gz','rt',encoding='utf-8') as f:validation=[json.loads(l) for l in f]
        with gzip.open(source/'fit-traces.jsonl.gz','rt',encoding='utf-8') as f:bulk=[json.loads(l) for l in f]
        results.append({'label':parent['label'],'dataset':parent['dataset'],
                        **summarize(json.loads((source/'program-audits.json').read_text()),validation,bulk)})
    output,storage=persistent_task_output(Path.cwd(),Path(args.storage_root),'deconvolution-source-unit-diagnostics',args.run_id,
                                         estimated_output_bytes=4*2**20,scratch_bytes=64*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'parents':parents,'storage':storage}
    write_json(output/'config.json',record);write_json(output/'summary.json',{'parents':results,'new_fits':0,'method_selection':False})
    write_json(output/'completed.json',{**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}})
    print(json.dumps({'complete':True,'output':str(output),'parent_count':len(results),'new_fits':0}),flush=True)


if __name__=='__main__':main()
