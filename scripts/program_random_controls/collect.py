"""Slurm-only complete75-producer/100-point additional random control analysis."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-random-program-controls-v1.json'))
    for name in ['layout','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','run-id','expected-source']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual random-control statistics and figures require Slurm and exact submitted source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.program_random_controls.plan import collect_points
    from emfm.evaluation.program_random_controls.plots import plot_controls
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan_path=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan_path.read_text());root=validated_persistent_root(Path.cwd(),a.storage_root)
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact full original random-control layout required')
    layout=json.loads(a.layout.read_text())
    if set(layout)!={'reference','controllers','anchors'}:raise ValueError('Original reference, all three anchors and complete controller list required')
    refspec=settings['reference_parent'];ref,status=Path(layout['reference']['directory']),Path(layout['reference']['status'])
    if (ref.is_symlink() or not ref.resolve().is_relative_to(root/'runs/deconvolution-capacity-evidence')
            or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs') or sha256_file(status)!=refspec['status_sha256']):
        raise ValueError('Owned exact reference/status required')
    d=validated_method_run(ref,status,refspec['source'],refspec['manifest_sha256'])
    if d['job_id']!=refspec['job_id'] or d['protocol_sha256']!=refspec['protocol_sha256']:raise ValueError('Original capacity reference protocol required')
    reference=json.loads((ref/'curves.json').read_text());summaries=[];sources=set();anchors=[]
    if len(layout['anchors'])!=3:raise ValueError('All three original M4 anchor producers required')
    entries=[(True,r) for r in layout['anchors']]+[(False,r) for r in layout['controllers']]
    for is_anchor,entry in entries:
        folder,state=Path(entry['directory']),Path(entry['status'])
        if (folder.is_symlink() or not folder.resolve().is_relative_to(root/'runs/deconvolution-random-program-controller')
                or state.is_symlink() or not state.resolve().is_relative_to(Path.cwd()/'logs') or sha256_file(state)!=entry['status_sha256']):
            raise ValueError('Owned exact completed controller/status required')
        done=validated_method_run(folder,state,entry['source'],entry['manifest_sha256'])
        if done['protocol_sha256']!=sha256_file(plan_path) or done['anchor']!=is_anchor:
            raise ValueError('Identical protocol and declared anchor/additional-seed role required')
        summary=json.loads((folder/'summary.json').read_text());child=Path(summary['child_directory'])
        category='deconvolution-program-capacity'+('' if done['dataset']=='kang-baron' else '-native')
        if child.is_symlink() or not child.resolve().is_relative_to(root/'runs'/category):raise ValueError('Owned original scientific child required')
        c=validated_method_run(child,state,entry['source'],summary['child_manifest_sha256'])
        if c['job_id']!=done['job_id'] or c['protocol_sha256']!=sha256_file(folder/'derived-count-plan.json'):
            raise ValueError('Exact same-job/source/derived-protocol original child required')
        if is_anchor:
            if done['M']!=4 or done['random_seed'] is not None or not summary['original_random_anchor_replayed']:
                raise ValueError('Original M4 learned and random anchor must actually replay')
            anchors.append(summary)
        else:summaries.append(summary)
        sources.add(done['source_commit'])
    if {r['dataset'] for r in anchors}!={'kang-baron','cellbench','gse220605'}:
        raise ValueError('Every original benchmark must have a replayed M4 anchor')
    if len(sources)!=1:raise ValueError('One immutable inference source for every additional control required')
    points,ranges=collect_points(summaries,settings,reference)
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-random-program-summary',a.run_id,
        estimated_output_bytes=16*2**20,scratch_bytes=128*2**20)
    (output/'points.json').write_text(json.dumps(points,indent=2));(output/'seed-ranges.json').write_text(json.dumps(ranges,indent=2))
    summary={'expected_controllers':75,'recorded_controllers':len(summaries),'expected_points':100,'recorded_points':len(points),
        'all_learned_metrics_replayed':True,'all_seed_failures_retained':True,'main_M_reselected':False,
        'population_confidence_intervals':False,'successful_subset_ranges_produced':False,'inference_source':next(iter(sources))}
    (output/'summary.json').write_text(json.dumps(summary,indent=2));plot_controls(points,reference,settings,output)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(plan_path),
        'layout_sha256':a.layout_sha256,'storage':storage,'complete':True,'artifacts':{
            q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}}
    (output/'completed.json').write_text(json.dumps(record,indent=2));print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
