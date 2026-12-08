"""Separate read-only Slurm scoring of all four complete biological adaptations."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['producers','runs-root','original-input','original-status','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['run-id','expected-source']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual adapted biological scoring requires Slurm and exact submitted source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.models.biological_fm.adapted_evaluation import MODELS,validate_adaptation
    from emfm.models.biological_fm.evaluation import score_original_cases
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan=a.producers if a.producers.is_absolute() else code/a.producers
    spec=json.loads(plan.read_text());root=validated_persistent_root(Path.cwd(),a.storage_root)
    parent=json.loads((code/'configs/deconvolution-biological-fm-inputs-v1.json').read_text())['input_parent']
    for path,base in [(a.runs_root,root/'runs'),(a.original_input,root/'runs/external-baseline-inputs'),(a.original_status,Path.cwd()/'logs')]:
        if path.is_symlink() or not path.resolve().is_relative_to(base):raise ValueError('Exact owned original task paths required')
    if set(spec)!=set(MODELS) or sha256_file(a.original_status)!=parent['status_sha256']:
        raise ValueError('All four original adaptations and unchanged original input status required')
    index,original=validated_bundle(a.original_input,a.original_status,parent['source'],parent['manifest_sha256'])
    if original['job_id']!=parent['job_id'] or original['protocol_sha256']!=parent['protocol_sha256']:
        raise ValueError('Exact original full four-benchmark input bundle required')
    accepted={}
    for model,s in spec.items():
        if Path(s['run_id']).name!=s['run_id'] or s['run_id'] in ['.','..']:raise ValueError('Literal exact adaptation run ID required')
        stage=MODELS[model];folder=a.runs_root/('biological-fm-native-'+stage)/s['run_id']
        status=Path.cwd()/'logs'/('job-'+s['job_id']+'-status.json')
        if sha256_file(status)!=s['status_sha256']:raise ValueError('Exact submitted adaptation status SHA required')
        encoded,done=validate_adaptation(folder,status,s['source'],s['manifest_sha256'],model,code)
        if done['job_id']!=s['job_id']:raise ValueError('Exact successful adaptation job required')
        accepted[model]=(folder,encoded)
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'biological-fm-native-adapted-evaluation',a.run_id,estimated_output_bytes=4*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'producers':spec,
        'producer_plan_sha256':sha256_file(plan),'original_input_manifest_sha256':parent['manifest_sha256'],'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2));rows=[];metrics=[]
    for model,(folder,encoded) in accepted.items():
        r,m=score_original_cases(index,encoded,folder,a.original_input,model+'-'+MODELS[model]);rows.extend(r);metrics.extend(m)
    (output/'folds.json').write_text(json.dumps(rows,indent=2))
    (output/'summary.json').write_text(json.dumps({'metrics':metrics,'all_four_adaptations_complete':True,
        'original_cases_per_model':20,'read_only_after_fitting':True,'no_new_benchmark':True},indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'complete':True,'metrics':metrics}),flush=True)


if __name__=='__main__':main()
