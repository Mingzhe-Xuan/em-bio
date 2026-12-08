"""Adopt exactly the complete original-donor refitting pilot without failures deleted."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-donor-bootstrap-v1.json'))
    p.add_argument('--dataset',choices=['kang','baron'],required=True)
    for name in ['layout','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual refitting pilot statistics require Slurm and exact submitted source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.donor_bootstrap.study import summarize_chunks
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan_path=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan_path.read_text());root=validated_persistent_root(Path.cwd(),a.storage_root)
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact complete pilot chunk layout required')
    layout=json.loads(a.layout.read_text());parents=[];sources=set()
    for entry in layout:
        directory,status=Path(entry['directory']),Path(entry['status'])
        if (directory.is_symlink() or not directory.resolve().is_relative_to(root/'runs'/'deconvolution-donor-bootstrap')
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs') or sha256_file(status)!=entry['status_sha256']):
            raise ValueError('Owned immutable pilot producer/status required')
        d=validated_method_run(directory,status,entry['source'],entry['manifest_sha256'])
        if d['dataset']!=a.dataset or d['protocol_sha256']!=sha256_file(plan_path) or d['model_plan_sha256']!=settings['model_plan_sha256'] or d['replay_only']:
            raise ValueError('Identical original protocol/estimator and actual refitted pilot chunks required')
        sources.add(d['source_commit']);parents.append(directory)
    if len(sources)!=1:raise ValueError('One identical refitting source across every pilot chunk required')
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-donor-bootstrap-summary',a.run_id,
        estimated_output_bytes=32*2**20,scratch_bytes=64*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(plan_path),
            'layout_sha256':a.layout_sha256,'refitting_source':next(iter(sources)),'dataset':a.dataset,'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    summary=summarize_chunks(parents,settings,a.dataset,output)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
