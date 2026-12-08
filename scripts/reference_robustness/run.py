"""Slurm-only original-panel reference molecule-depth or actual-donor perturbation."""
import argparse,json,os
from functools import partial
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-reference-robustness-v1.json'))
    p.add_argument('--dataset',choices=['kang','baron'],required=True)
    p.add_argument('--scenario',choices=['reference_depth','reference_units'],required=True)
    for name in ['layout','archive-cache','rscript','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual reference aggregation, perturbation, refits, scores and plots require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.models.author_emixed import verified_emixed_core
    from emfm.evaluation.external_baselines.io import validated_method_run,validated_bundle
    from emfm.evaluation.donor_bootstrap.inputs import load_cases
    from emfm.evaluation.donor_bootstrap.fitting import refit
    from emfm.evaluation.reference_robustness.study import run,plots
    from emfm.evaluation.reference_robustness.perturb import DEPTHS,FRACTIONS
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan_path=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan_path.read_text());bootstrap_path=code/settings['original_input_protocol']
    if (settings['reference_depth_retention']!=list(DEPTHS) or settings['reference_unit_retention']!=list(FRACTIONS)
            or settings['methods']!=['shared_count4','raw_free','emixed-rna'] or settings['primary_M']!=4
            or settings['minimum_actual_training_donors']!=2 or settings['query_or_scoring_truth_modified']
            or len(settings['seeds'])!=5 or len(set(settings['seeds']))!=5):
        raise ValueError('Frozen grid, methods, five technical seeds and unchanged scoring target required')
    if sha256_file(bootstrap_path)!=settings['original_input_protocol_sha256']:raise ValueError('Frozen original cohort/input protocol required')
    bootstrap=json.loads(bootstrap_path.read_text());model_path=code/bootstrap['model_plan'];author_path=code/bootstrap['author_manifest']
    if sha256_file(model_path)!=bootstrap['model_plan_sha256'] or sha256_file(author_path)!=bootstrap['author_manifest_sha256']:
        raise ValueError('Original estimator and author source/budgets required')
    model=json.loads(model_path.read_text());verified_emixed_core(a.archive_cache,author_path)
    root=validated_persistent_root(Path.cwd(),a.storage_root)
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact original input layout required')
    layout=json.loads(a.layout.read_text())
    if set(layout)!=set(bootstrap['parents']):raise ValueError('Exactly the original three producers required')
    parents={}
    for name,spec in bootstrap['parents'].items():
        folder,status=Path(layout[name]['directory']),Path(layout[name]['status'])
        if (folder.is_symlink() or not folder.resolve().is_relative_to(root/'runs'/spec['category'])
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs') or sha256_file(status)!=spec['status_sha256']):
            raise ValueError('Owned frozen original producers and durable statuses required')
        if name=='input-bundle':index,record=validated_bundle(folder,status,spec['source'],spec['manifest_sha256'])
        else:record=validated_method_run(folder,status,spec['source'],spec['manifest_sha256'])
        if record['protocol_sha256']!=spec['protocol_sha256'] or record['job_id']!=spec['job_id']:raise ValueError('Original protocol/job required')
        parents[name]=folder
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-reference-robustness',a.run_id,
        estimated_output_bytes=512*2**20,scratch_bytes=512*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(plan_path),
        'original_input_protocol_sha256':sha256_file(bootstrap_path),'layout_sha256':a.layout_sha256,'dataset':a.dataset,'scenario':a.scenario,'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    cases=load_cases(parents['main-biology'],parents['input-bundle'],index,parents['emixed-rna'],bootstrap,model,a.dataset)
    genes={c['case_id']:c['genes'] for c in json.loads((parents['main-biology']/'cases.json').read_text()) if c['dataset']==a.dataset}
    base_fit=partial(refit,model_plan=model,minimum_training_donors=bootstrap['minimum_training_donors'],
        archive_cache=a.archive_cache,rscript=a.rscript,author_manifest=author_path)
    def fit(context,donors,multiplicity):return base_fit(context,donors=donors,multiplicity=multiplicity)
    summary=run(cases,genes,bootstrap,model,a.dataset,output,fit,settings['seeds'],a.scenario)
    plots(summary['points'],output)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
