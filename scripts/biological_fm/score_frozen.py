"""Slurm-only read-only evaluation of four complete original native controls."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['producers','runs-root','original-input','original-status','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['run-id','expected-source']:p.add_argument('--'+name,required=True)
    p.add_argument('--extra-model-profile',choices=['original316-v1'])
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual biological native scoring requires Slurm and exact submitted source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_bundle,validated_method_run
    from emfm.models.biological_fm.encoding import MODELS,EXTRA_MODELS
    from emfm.models.biological_fm.evaluation import score_original_cases
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan=a.producers if a.producers.is_absolute() else code/a.producers
    spec=json.loads(plan.read_text())
    parent=json.loads((code/'configs/deconvolution-biological-fm-inputs-v1.json').read_text())['input_parent']
    fitting_plan=code/('configs/deconvolution-biological-native-original316-v1.json' if a.extra_model_profile
                       else 'configs/deconvolution-biological-native-frozen-v1.json')
    protocol=sha256_file(fitting_plan)
    prepared=json.loads(fitting_plan.read_text())['input_parent']
    root=validated_persistent_root(Path.cwd(),a.storage_root)
    for path,base in [(a.runs_root,root/'runs/biological-fm-native-frozen'),(a.original_input,root/'runs/external-baseline-inputs'),
                      (a.original_status,Path.cwd()/'logs')]:
        if path.is_symlink() or not path.resolve().is_relative_to(base):raise ValueError('Exact owned task input paths required')
    expected_models=EXTRA_MODELS if a.extra_model_profile else MODELS
    if set(spec)!=set(expected_models) or sha256_file(a.original_status)!=parent['status_sha256']:
        raise ValueError('All declared original native models and original input status required')
    index,original=validated_bundle(a.original_input,a.original_status,parent['source'],parent['manifest_sha256'])
    if original['job_id']!=parent['job_id'] or original['protocol_sha256']!=parent['protocol_sha256']:
        raise ValueError('Exact original3688 bundle identity required')
    accepted={}
    for model,s in spec.items():
        if Path(s['run_id']).name!=s['run_id'] or s['run_id'] in ['.','..']:raise ValueError('Safe exact producer run ID required')
        folder=a.runs_root/s['run_id'];status=Path.cwd()/'logs'/('job-'+s['job_id']+'-status.json')
        if sha256_file(status)!=s['status_sha256']:raise ValueError('Exact submitted producer status SHA required')
        done=validated_method_run(folder,status,s['source'],s['manifest_sha256'])
        if (done['model']!=model or done['protocol_sha256']!=protocol or done['original_cases']!=20
                or done['input_source']!=prepared['source'] or done['input_manifest_sha256']!=prepared['manifest_sha256']
                or not done['checkpoint_replay_verified'] or not done['native_loader_replay_verified']
                or done['real_mixture_training_labels']!=0 or done['evaluation_truth_loaded'] is not False):
            raise ValueError('Complete query-blind original native protocol and replayed producer required')
        if done.get('state_panel_policy','publisher-default')!=s['state_panel_policy']:
            raise ValueError('Exact disclosed native input compatibility policy required')
        if a.extra_model_profile and done.get('extra_model_profile')!=a.extra_model_profile:
            raise ValueError('Explicit separate original316 producer profile required')
        accepted[model]=(folder,json.loads((folder/'index.json').read_text()))
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'biological-fm-native-frozen-evaluation',a.run_id,
        estimated_output_bytes=2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'producers':spec,
            'producer_plan_sha256':sha256_file(plan),'original_input_manifest_sha256':parent['manifest_sha256'],'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2));rows=[];metrics=[]
    for model,(folder,encoded) in accepted.items():
        r,m=score_original_cases(index,encoded,folder,a.original_input,model);rows.extend(r);metrics.extend(m)
    (output/'folds.json').write_text(json.dumps(rows,indent=2))
    summary={'metrics':metrics,'original_cases_per_model':20,'read_only_after_fitting':True,'no_new_benchmark':True}
    if a.extra_model_profile:summary.update(all_declared_models_complete=True,extra_model_profile=a.extra_model_profile)
    else:summary['all_four_models_complete']=True
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'complete':True,'metrics':metrics}),flush=True)


if __name__=='__main__':main()
