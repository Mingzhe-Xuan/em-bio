"""Slurm-only adoption and balanced summary of all eight donor producers."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-state-mixture-v1.json'))
    p.add_argument('--layout',type=Path,required=True);p.add_argument('--layout-sha256',required=True)
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--expected-source',required=True)
    p.add_argument('--plots',action='store_true')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual donor-balanced mechanism statistics require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.state_mixture.summary import summarize_state_mixture,plot_drift
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan_path=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan_path.read_text());root=validated_persistent_root(Path.cwd(),a.storage_root)
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact complete donor producer layout required')
    layout=json.loads(a.layout.read_text())
    if set(layout)!=set(settings['donors']):raise ValueError('No omitted or substituted original donor allowed')
    parents=[];sources=set()
    for donor,spec in layout.items():
        directory,status=Path(spec['directory']),Path(spec['status'])
        if (directory.is_symlink() or not directory.resolve().is_relative_to(root/'runs'/'deconvolution-state-mixture')
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs')
                or sha256_file(status)!=spec['status_sha256']):
            raise ValueError('Owned immutable donor producers and successful exact statuses required')
        d=validated_method_run(directory,status,spec['source'],spec['manifest_sha256'])
        if d['donor']!=donor or d['protocol_sha256']!=sha256_file(plan_path):
            raise ValueError('Identical predeclared protocol and complete original donor identities required')
        parents.append(directory);sources.add(d['source_commit'])
    if len(sources)!=1:raise ValueError('Do not splice different algorithm source versions across donors')
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-state-mixture-summary',a.run_id,
        estimated_output_bytes=64*2**20,scratch_bytes=128*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],
            'protocol_sha256':sha256_file(plan_path),'layout_sha256':a.layout_sha256,
            'donor_source':next(iter(sources)),'storage':storage,'plots_requested':a.plots}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    summary=summarize_state_mixture(parents,settings,output)
    if a.plots:
        from emfm.evaluation.fixed_rna_mechanism.figures import plot_curves
        plot_curves(output,x_label='Within-type stimulated-state RNA share (nominal)')
        plot_drift(output)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
