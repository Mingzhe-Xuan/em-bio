"""Slurm read-only collector of every original whole-cohort deletion."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['producers','runs-root','storage-root']:p.add_argument('--'+key,type=Path,required=True)
    for key in ['run-id','expected-source']:p.add_argument('--'+key,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Scientific uncertainty aggregation and figures require Slurm and exact submitted source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.reference_uncertainty.collection import check_design,plot_deletions
    from emfm.evaluation.paired_analysis.study import write_json,write_rows
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),a.storage_root);code=Path(__file__).resolve().parents[2]
    producers=a.producers if a.producers.is_absolute() else code/a.producers;spec=json.loads(producers.read_text())
    plan=json.loads((code/'configs/deconvolution-donor-bootstrap-v1.json').read_text())
    if set(spec)!=set(plan['datasets']) or a.runs_root.is_symlink() or a.runs_root.resolve()!=root/'runs/deconvolution-reference-uncertainty':
        raise ValueError('Both exact original cohort producers and owned runs required')
    accepted=[]
    for dataset,s in spec.items():
        if Path(s['run_id']).name!=s['run_id'] or s['run_id'] in ['.','..']:raise ValueError('Literal owned producer run ID required')
        folder=a.runs_root/s['run_id'];status=Path.cwd()/'logs'/('job-'+s['job_id']+'-status.json')
        if sha256_file(status)!=s['status_sha256']:raise ValueError('Exact original durable producer status required')
        done=validated_method_run(folder,status,s['source'],s['manifest_sha256'])
        if (done['job_id']!=s['job_id'] or done['dataset']!=dataset
                or done['analysis']!='whole-cohort-delete-one-full-refit-v1'
                or not json.loads((folder/'all-ones-replay.json').read_text())['complete']):
            raise ValueError('Successful exact whole-cohort producer and original anchor required')
        summary=json.loads((folder/'summary.json').read_text());rows=json.loads((folder/'deletion-results.json').read_text())
        check_design(summary,rows,plan['datasets'][dataset]['donors']);accepted.append((dataset,summary,rows))
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-reference-uncertainty-summary',a.run_id,
        estimated_output_bytes=8*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'producer_plan_sha256':sha256_file(producers),
        'producers':spec,'storage':storage,'read_only_after_refitting':True,'nominal_population_CI':False}
    write_json(output/'config.json',record)
    write_json(output/'summary.json',{'datasets':{d:s for d,s,_ in accepted},'complete_original_donor_designs':True,
        'all_parent_artifacts_verified':True,'full_reference_and_program_refits':True,'new_p_values_or_CI':False})
    write_rows(output/'paired-effects.tsv',[{'dataset':d,**r} for d,_,rows in accepted for r in rows])
    plot_deletions(accepted,output)
    write_json(output/'completed.json',{**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}})
    print(json.dumps({'complete':True,'datasets':[d for d,_,_ in accepted]}),flush=True)


if __name__=='__main__':main()
