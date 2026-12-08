"""Separate Slurm-only whole-cohort donor deletion, with full refitting."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-donor-bootstrap-v1.json'))
    p.add_argument('--dataset',choices=['kang','baron'],required=True)
    for name in ['layout','archive-cache','rscript','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Real reference uncertainty refitting requires Slurm and exact submitted source')
    from emfm.data.download import sha256_file
    from emfm.models.author_emixed import verified_emixed_core
    from emfm.evaluation.external_baselines.io import validated_method_run,validated_bundle
    from emfm.evaluation.donor_bootstrap.inputs import load_cases
    from emfm.evaluation.donor_bootstrap.fitting import refit
    from emfm.evaluation.reference_uncertainty.study import run
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan.read_text());model_path=code/settings['model_plan'];author_path=code/settings['author_manifest']
    if sha256_file(model_path)!=settings['model_plan_sha256'] or sha256_file(author_path)!=settings['author_manifest_sha256']:
        raise ValueError('Unchanged original model and author source pins required')
    model=json.loads(model_path.read_text())
    if settings['methods']!=['shared_count4','emixed-rna'] or settings['primary_method']!='shared_count4' or model['program_groups']!=4:
        raise ValueError('Unchanged primary M4 and native EMixed budgets required')
    verified_emixed_core(a.archive_cache,author_path);root=validated_persistent_root(Path.cwd(),a.storage_root)
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact original input layout required')
    layout=json.loads(a.layout.read_text())
    if set(layout)!=set(settings['parents']):raise ValueError('All original pinned parents required')
    parents={}
    for name,spec in settings['parents'].items():
        folder,status=Path(layout[name]['directory']),Path(layout[name]['status'])
        if (folder.is_symlink() or not folder.resolve().is_relative_to(root/'runs'/spec['category'])
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs') or sha256_file(status)!=spec['status_sha256']):
            raise ValueError('Owned original paths and exact durable statuses required')
        if name=='input-bundle':index,record=validated_bundle(folder,status,spec['source'],spec['manifest_sha256'])
        else:record=validated_method_run(folder,status,spec['source'],spec['manifest_sha256'])
        if record['protocol_sha256']!=spec['protocol_sha256'] or record['job_id']!=spec['job_id']:
            raise ValueError('Original exact producer and protocol required')
        parents[name]=folder
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-reference-uncertainty',a.run_id,
        estimated_output_bytes=512*2**20,scratch_bytes=512*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(plan),
        'analysis':'whole-cohort-delete-one-full-refit-v1','model_plan_sha256':sha256_file(model_path),
        'layout_sha256':a.layout_sha256,'dataset':a.dataset,'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    cases=load_cases(parents['main-biology'],parents['input-bundle'],index,parents['emixed-rna'],settings,model,a.dataset)
    def fit(context,donors,multiplicity):
        return refit(context,donors,multiplicity,model,minimum_training_donors=settings['minimum_training_donors'],
            archive_cache=a.archive_cache,rscript=a.rscript,author_manifest=author_path)
    summary=run(cases,settings,a.dataset,output,fit)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
