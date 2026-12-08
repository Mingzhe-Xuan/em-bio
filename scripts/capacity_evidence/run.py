"""Slurm-only read-only evidence from all original fixed-capacity producers."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-capacity-evidence-v1.json'))
    for name in ('layout','storage-root'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('layout-sha256','expected-source','run-id'):p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual capacity evidence and scientific figures require Slurm and exact submitted source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.capacity_evidence.study import run,plot
    from emfm.infrastructure.persistent_workspace import persistent_task_output,validated_persistent_root
    code=Path(__file__).resolve().parents[2];path=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(path.read_text());root=validated_persistent_root(Path.cwd(),a.storage_root)
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact producer layout required')
    layout=json.loads(a.layout.read_text());entries=[]
    if set(layout)!=set(settings['parents']):raise ValueError('All fifteen original completed parents required')
    for name,spec in settings['parents'].items():
        entry=layout[name];status=Path(entry['status']);controller=Path(entry['controller']);child=Path(entry['child'])
        for item,allowed in ((status,Path.cwd()/'logs'),(controller,root/'runs/deconvolution-program-capacity-controller'),
                             (child,root/'runs'/spec['child_category'])):
            if item.is_symlink() or not item.resolve().is_relative_to(allowed.resolve()):raise ValueError('Owned original producer only')
        if sha256_file(status)!=spec['status_sha256']:raise ValueError('Original successful status SHA required')
        for prefix,directory in (('controller',controller),('child',child)):
            d=validated_method_run(directory,status,spec['source'],spec[prefix+'_manifest_sha256'])
            if d['job_id']!=spec['job_id'] or d['protocol_sha256']!=spec[prefix+'_protocol_sha256']:
                raise ValueError('Exact original producer job and own protocol required')
        summary=json.loads((controller/'summary.json').read_text())
        if Path(summary['child_directory'])!=child or summary['child_manifest_sha256']!=spec['child_manifest_sha256']:
            raise ValueError('Exact original controller-child edge required')
        for dataset in (('kang','baron') if spec['dataset']=='kang-baron' else (spec['dataset'],)):
            entries.append({'directory':child,'controller_summary':summary,'dataset':dataset,'M':spec['M']})
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-capacity-evidence',a.run_id,
        estimated_output_bytes=128*2**20,scratch_bytes=512*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'storage':storage,
            'protocol_sha256':sha256_file(path),'layout_sha256':a.layout_sha256}
    (output/'config.json').write_text(json.dumps(record,indent=2));summary=run(entries,output);plot(output)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        f.name:{'size':f.stat().st_size,'sha256':sha256_file(f)} for f in output.iterdir() if f.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
