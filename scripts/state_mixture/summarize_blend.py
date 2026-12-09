"""Slurm-only strong-control summary gated by the original mechanism replay."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['layout','original-layout','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','original-layout-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    p.add_argument('--plots',action='store_true');a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual original-query replay and mechanism aggregation require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.state_mixture.replay import replay_original_mechanism
    from emfm.evaluation.state_mixture.summary import summarize_state_mixture,plot_drift
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];root=validated_persistent_root(Path.cwd(),a.storage_root)
    plan_path=code/'configs/deconvolution-state-mixture-strong-blend-v1.json'
    old_path=code/'configs/deconvolution-state-mixture-v1.json'
    settings=json.loads(plan_path.read_text());original_settings=json.loads(old_path.read_text())
    def validate_layout(path,digest,protocol):
        if path.is_symlink() or sha256_file(path)!=digest:raise ValueError('Exact frozen full donor layout required')
        layout=json.loads(path.read_text());folders={};sources=set()
        if set(layout)!=set(settings['donors']):raise ValueError('No missing or substituted original donor allowed')
        for donor,spec in layout.items():
            folder,status=Path(spec['directory']),Path(spec['status'])
            if (folder.is_symlink() or not folder.resolve().is_relative_to(root/'runs/deconvolution-state-mixture')
                    or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs')
                    or sha256_file(status)!=spec['status_sha256']):
                raise ValueError('Owned original producer and exact successful status required')
            done=validated_method_run(folder,status,spec['source'],spec['manifest_sha256'])
            if done['donor']!=donor or done['protocol_sha256']!=protocol:raise ValueError('Exact donor and protocol required')
            folders[donor]=folder;sources.add(done['source_commit'])
        if len(sources)!=1:raise ValueError('No source-version splicing within a complete experiment')
        return folders,layout
    old,old_layout=validate_layout(a.original_layout,a.original_layout_sha256,sha256_file(old_path))
    new,new_layout=validate_layout(a.layout,a.layout_sha256,sha256_file(plan_path))
    proof=replay_original_mechanism(old,new,original_settings,settings)
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-state-mixture-summary',a.run_id,
        estimated_output_bytes=64*2**20,scratch_bytes=128*2**20)
    record=dict(source_commit=a.expected_source,job_id=os.environ['SLURM_JOB_ID'],storage=storage,
        protocol_sha256=sha256_file(plan_path),original_protocol_sha256=sha256_file(old_path),
        layout_sha256=a.layout_sha256,original_layout_sha256=a.original_layout_sha256,
        new_parents=new_layout,original_parents=old_layout,no_refits=True,
        all_original_queries_and_six_method_outputs_replayed=True)
    (output/'config.json').write_text(json.dumps(record,indent=2))
    (output/'original-experiment-replay.json').write_text(json.dumps(proof,indent=2))
    summary=summarize_state_mixture([new[d] for d in settings['donors']],settings,output)
    if a.plots:
        from emfm.evaluation.fixed_rna_mechanism.figures import plot_curves
        plot_curves(output,x_label='Within-type stimulated-state RNA share (nominal)');plot_drift(output)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:dict(size=q.stat().st_size,sha256=sha256_file(q)) for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps(dict(output=str(output),replay=proof,summary=summary)),flush=True)


if __name__=='__main__':main()
