"""Audit a complete formal producer and summarize timings without refitting."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['layout','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    p.add_argument('--plots',action='store_true');a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual full-producer audit and scientific aggregation require Slurm and exact source')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run,validated_bundle
    from emfm.evaluation.efficiency.reporting import collect,write_tables,plot_results
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),a.storage_root);code=Path(__file__).resolve().parents[2]
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact formal producer layout required')
    layout=json.loads(a.layout.read_text());parents={}
    if set(layout)!=set(['formal','input']):raise ValueError('Formal and original evaluation input producers required')
    for name,spec in layout.items():
        directory,status=Path(spec['directory']),Path(spec['status'])
        category='deconvolution-efficiency' if name=='formal' else 'external-baseline-inputs'
        if (directory.is_symlink() or not directory.resolve().is_relative_to(root/'runs'/category)
                or status.is_symlink() or not status.resolve().is_relative_to(Path.cwd()/'logs')
                or sha256_file(status)!=spec['status_sha256']):raise ValueError('Owned original producer and exact terminal status required')
        done=validated_method_run(directory,status,spec['source'],spec['manifest_sha256'])
        if done['job_id']!=spec['job_id']:raise ValueError('Exact original producer job required')
        parents[name]=directory
    formal=parents['formal'];config=json.loads((formal/'config.json').read_text())
    if config.get('native_extension_profile'):
        if (config['native_extension_profile']!='original316-v1'
                or config.get('native_extension_protocol_sha256')!=sha256_file(code/'configs/deconvolution-efficiency-original316-v1.json')):
            raise ValueError('Exact explicit original316 measurement extension protocol required')
    plan=code/'configs/deconvolution-efficiency-v1.json';settings=json.loads(plan.read_text())
    expected_input={k:v for k,v in layout['input'].items() if k!='job_id'}
    if (config['protocol_sha256']!=sha256_file(plan)
            or expected_input not in [{k:v for k,v in s.items() if k!='job_id'} for s in config['validated_parents']]):
        raise ValueError('Exact measurement protocol and original input parent required')
    spec=layout['input'];index,_=validated_bundle(parents['input'],Path(spec['status']),spec['source'],spec['manifest_sha256'])
    truths={}
    for item in config['workloads']:
        if item!=next(r for r in index if r['dataset']==item['dataset']):raise ValueError('Original first ordered fold required')
        with np.load(parents['input']/item['directory']/'evaluation.npz',allow_pickle=False) as z:
            truths[item['dataset']]={'truth':z['truth'].copy(),'ids':np.asarray(item['query_ids'])}
    results,accuracy,stages,summary=collect(formal,config,json.loads((formal/'measurements.json').read_text()),
        json.loads((formal/'schedule.json').read_text()),settings,truths)
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-efficiency-summary',a.run_id,
        estimated_output_bytes=32*2**20,scratch_bytes=128*2**20)
    record=dict(source_commit=a.expected_source,job_id=os.environ['SLURM_JOB_ID'],layout_sha256=a.layout_sha256,
        protocol_sha256=sha256_file(plan),parents=layout,storage=storage,no_estimator_refits=True,
        truth_read_only_after_original_fits=True,all_formal_artifacts_verified=True)
    (output/'config.json').write_text(json.dumps(record,indent=2));write_tables(output,results,accuracy,stages,summary)
    (output/'hardware.json').write_bytes((formal/'hardware.json').read_bytes())
    if a.plots:plot_results(output,results)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
