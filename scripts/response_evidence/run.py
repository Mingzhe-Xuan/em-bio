"""Slurm-only matched independent-response analysis of frozen source programs."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-response-evidence-v1.json'))
    for name in ['input','input-status','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['run-id','expected-source']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Independent biological response statistics and figures require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.response_evidence.study import run,plot
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];path=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(path.read_text());spec=settings['parent'];root=validated_persistent_root(Path.cwd(),a.storage_root)
    if (a.input.is_symlink() or not a.input.resolve().is_relative_to(root/'runs'/spec['category'])
            or a.input_status.is_symlink() or not a.input_status.resolve().is_relative_to(Path.cwd()/'logs')
            or sha256_file(a.input_status)!=spec['status_sha256']):
        raise ValueError('Owned exact successful original response producer required')
    parent=validated_method_run(a.input,a.input_status,spec['source'],spec['manifest_sha256'])
    if parent['job_id']!=spec['job_id'] or parent['protocol_sha256']!=spec['protocol_sha256']:
        raise ValueError('Exact original response job and own protocol required')
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-response-evidence',a.run_id,
        estimated_output_bytes=64*2**20,scratch_bytes=128*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(path),
            'parent_manifest_sha256':spec['manifest_sha256'],'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2));summary=run(a.input,settings,output);plot(output)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        f.name:{'size':f.stat().st_size,'sha256':sha256_file(f)} for f in output.iterdir() if f.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
