"""Slurm-only read-only padded figures from all four immutable original producers."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['layout','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','run-id','expected-source']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual reference figures require Slurm and exact submitted source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.reference_robustness.study import plots,checked_plot_points
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),a.storage_root)
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact frozen four-producer layout required')
    layout=json.loads(a.layout.read_text());expected={(d,s) for d in ['kang','baron'] for s in ['reference_depth','reference_units']}
    if len(layout)!=4 or {(r['dataset'],r['scenario']) for r in layout}!=expected:raise ValueError('All four original diagnostics required')
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-reference-robustness-figures',a.run_id,
        estimated_output_bytes=16*2**20,scratch_bytes=128*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'layout_sha256':a.layout_sha256,
            'storage':storage,'refitted':False,'curve_values_modified':False,'original_producers':layout}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    original_protocol=Path(__file__).resolve().parents[2]/'configs/deconvolution-reference-robustness-v1.json'
    for entry in layout:
        parent,status=Path(entry['directory']),Path(entry['status'])
        if (parent.is_symlink() or not parent.resolve().is_relative_to(root/'runs/deconvolution-reference-robustness')
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs')
                or sha256_file(status)!=entry['status_sha256'] or entry['source']!='5b588b6fac9edae30f89d3d24f91f99671271817'):
            raise ValueError('Exact owned immutable original diagnostic/status required')
        done=validated_method_run(parent,status,entry['source'],entry['manifest_sha256'])
        if done['protocol_sha256']!=sha256_file(original_protocol) or (done['dataset'],done['scenario'])!=(entry['dataset'],entry['scenario']):
            raise ValueError('Original same diagnostic protocol/identity required')
        points=json.loads((parent/'curve-points.json').read_text());checked_plot_points(points,entry['dataset'],entry['scenario'])
        stem=entry['dataset']+'-'+entry['scenario'];temporary=output/(stem+'-render');temporary.mkdir()
        plots(points,temporary,dataset=entry['dataset'],scenario=entry['scenario'])
        for extension in ['pdf','svg']:(temporary/('reference-robustness.'+extension)).rename(output/(stem+'.'+extension))
        temporary.rmdir()
        (output/(stem+'-original-curve-points.json')).write_bytes((parent/'curve-points.json').read_bytes())
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'refitted':False,'curve_values_modified':False}),flush=True)


if __name__=='__main__':main()
