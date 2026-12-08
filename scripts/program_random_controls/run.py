"""Slurm-only extra matched-random controls delegated to original count runners."""
import argparse,json,os,subprocess,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-random-program-controls-v1.json'))
    for name in ['layout','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','run-id','expected-source']:p.add_argument('--'+name,required=True)
    p.add_argument('--dataset',choices=['kang-baron','cellbench','gse220605'])
    p.add_argument('--program-count',type=int);p.add_argument('--random-seed',type=int);p.add_argument('--anchor',action='store_true')
    p.add_argument('--array-task',action='store_true');a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual random-program controls require Slurm and exact submitted source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.program_random_controls.plan import control_grid,random_control_plan,checked_metrics
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan_path=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan_path.read_text());grid=control_grid(settings)
    if a.array_task:
        if a.anchor or any(v is not None for v in [a.dataset,a.program_count,a.random_seed]):p.error('Array task selects only the fixed additional-seed grid')
        index=int(os.environ['SLURM_ARRAY_TASK_ID'])
        if not 0<=index<len(grid):p.error('Exact fixed array task index required')
        item=grid[index];a.dataset=item['dataset'];a.program_count=item['M'];a.random_seed=item['random_seed'];a.run_id+='-task-'+str(index)
    elif a.dataset is None or a.program_count is None:p.error('Explicit anchor or additional-seed setting required')
    capacity_path=code/settings['capacity_protocol']
    if sha256_file(capacity_path)!=settings['capacity_protocol_sha256']:raise ValueError('Frozen original capacity protocol required')
    capacity=json.loads(capacity_path.read_text());base=json.loads((code/capacity['base_protocol']).read_text())
    derived=random_control_plan(base,capacity,settings,a.program_count,a.random_seed,anchor=a.anchor)
    root=validated_persistent_root(Path.cwd(),a.storage_root)
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact original reference/biological layout required')
    layout=json.loads(a.layout.read_text())
    if set(layout)!={'reference','biological'}:raise ValueError('Only original capacity reference and original biological parents allowed')
    spec=settings['reference_parent'];reference_dir,status=Path(layout['reference']['directory']),Path(layout['reference']['status'])
    if (reference_dir.is_symlink() or not reference_dir.resolve().is_relative_to(root/'runs/deconvolution-capacity-evidence')
            or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs') or sha256_file(status)!=spec['status_sha256']):
        raise ValueError('Owned exact original capacity evidence/status required')
    d=validated_method_run(reference_dir,status,spec['source'],spec['manifest_sha256'])
    if d['job_id']!=spec['job_id'] or d['protocol_sha256']!=spec['protocol_sha256']:raise ValueError('Original capacity evidence job/protocol required')
    reference=json.loads((reference_dir/'curves.json').read_text())
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-random-program-controller',a.run_id,
        estimated_output_bytes=16*2**20,scratch_bytes=512*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(plan_path),
        'layout_sha256':a.layout_sha256,'dataset':a.dataset,'M':a.program_count,'random_seed':a.random_seed,'anchor':a.anchor,'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2));derived_path=output/'derived-count-plan.json';derived_path.write_text(json.dumps(derived,indent=2))
    biological=a.dataset=='kang-baron';script='run.py' if biological else 'run_native.py'
    command=[sys.executable,str(code/'scripts/count_supported_programs'/script),'--plan',str(derived_path),
        '--storage-root',str(root),'--run-id',a.run_id,'--expected-source',a.expected_source]
    if biological:
        prefixes=['raw','baseline','kang','baron','pancreas','profile','coherent','program']
        if set(layout['biological'])!=set(prefixes):raise ValueError('All eight original biological parents required')
        for name in prefixes:
            entry=layout['biological'][name];folder=Path(entry['input']);state=Path(entry['status'])
            if (folder.is_symlink() or not folder.resolve().is_relative_to(root/'runs')
                    or state.is_symlink() or not state.resolve().is_relative_to(Path.cwd()/'logs')):raise ValueError('Owned original biological inputs/statuses required')
            command+=['--'+name+'-input',str(folder),'--'+name+'-status',str(state)]
    else:command+=['--dataset',a.dataset]
    with (output/'delegated.stdout').open('x') as stdout,(output/'delegated.stderr').open('x') as stderr:
        result=subprocess.run(command,stdout=stdout,stderr=stderr)
    (output/'delegation.json').write_text(json.dumps({'command':command,'returncode':result.returncode},indent=2))
    if result.returncode:raise RuntimeError('Original count runner failed; every original attempt preserved')
    category='deconvolution-program-capacity'+('' if biological else '-native');child=root/'runs'/category/a.run_id
    done=json.loads((child/'completed.json').read_text())
    if not done['complete'] or done['source_commit']!=a.expected_source or done['job_id']!=os.environ['SLURM_JOB_ID'] or done['protocol_sha256']!=sha256_file(derived_path):
        raise ValueError('Same-job/source/protocol successful original count child required')
    for name,info in done['artifacts'].items():
        q=child/name
        if Path(name).name!=name or q.is_symlink() or q.stat().st_size!=info['size'] or sha256_file(q)!=info['sha256']:
            raise ValueError('Every original scientific child artifact must retain its full SHA')
    points=checked_metrics(json.loads((child/'summary.json').read_text()),a.dataset,a.program_count,a.random_seed,settings,reference,anchor=a.anchor)
    summary={'dataset':a.dataset,'M':a.program_count,'random_seed':a.random_seed,'anchor':a.anchor,'points':points,
        'all_learned_metrics_replayed':True,'original_random_anchor_replayed':True if a.anchor else None,
        'child_directory':str(child),'child_manifest_sha256':sha256_file(child/'completed.json'),
        'query_truth_used_for_seed_selection':False,'main_M_reselected':False,'seed_replicates_add_biological_units':False}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
