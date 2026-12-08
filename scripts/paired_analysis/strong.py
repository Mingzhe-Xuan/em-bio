"""Same original paired analysis for four additional complete author producers."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['layout','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','run-id','expected-source']:p.add_argument('--'+name,required=True)
    p.add_argument('--plots',action='store_true');a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual paired statistics require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_bundle,validated_method_run
    from emfm.evaluation.paired_analysis.strong import validate_comparator
    from emfm.evaluation.paired_analysis.study import run,plot_effects
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan=code/'configs/deconvolution-paired-strong-neighbors-v1.json';settings=json.loads(plan.read_text())
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact immutable explicit producer layout required')
    layout=json.loads(a.layout.read_text());root=validated_persistent_root(Path.cwd(),a.storage_root);parents={}
    if set(layout)!=set(settings['parents']):raise ValueError('All original main/input and four comparator parents required')
    for name,spec in settings['parents'].items():
        folder,status=Path(layout[name]['directory']),Path(layout[name]['status'])
        if (folder.is_symlink() or not folder.resolve().is_relative_to(root/'runs'/spec['category'])
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs') or sha256_file(status)!=spec['status_sha256']):
            raise ValueError('Owned original paths and exact durable statuses required')
        if name=='input-bundle':index,record=validated_bundle(folder,status,spec['source'],spec['manifest_sha256'])
        else:record=validated_method_run(folder,status,spec['source'],spec['manifest_sha256'])
        if name in settings['comparators']:validate_comparator(name,spec,record,settings['parents']['input-bundle'])
        elif record['job_id']!=spec['job_id'] or record['protocol_sha256']!=spec['protocol_sha256']:
            raise ValueError('Exact original primary/input producer and protocol required')
        parents[name]=folder
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-paired-analysis',a.run_id,estimated_output_bytes=64*2**20,scratch_bytes=128*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(plan),
        'layout_sha256':a.layout_sha256,'storage':storage,'original_paired_statistics_unchanged':True,'full_refits':False,'population_CI':False}
    (output/'config.json').write_text(json.dumps(record,indent=2));summary=run(parents['input-bundle'],index,parents,settings,output)
    if a.plots:plot_effects(output)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
