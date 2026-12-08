"""Slurm-only source-only native FM input preparation on original20 cases."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/deconvolution-biological-fm-inputs-v1.json'))
    for name in ['input','input-status','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['input-source','input-manifest-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual biological FM aggregation requires Slurm and exact submitted source')
    import numpy as np
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.data.biological_fm import biological_task
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];plan=a.plan if a.plan.is_absolute() else code/a.plan
    settings=json.loads(plan.read_text());root=validated_persistent_root(Path.cwd(),a.storage_root)
    spec=settings['input_parent']
    if (a.input.is_symlink() or not a.input.resolve().is_relative_to(root/'runs/external-baseline-inputs')
            or a.input_status.is_symlink() or not a.input_status.resolve().is_relative_to(Path.cwd()/'logs')
            or a.input_source!=spec['source'] or a.input_manifest_sha256!=spec['manifest_sha256']
            or sha256_file(a.input_status)!=spec['status_sha256']):
        raise ValueError('Original complete four-benchmark producer identity/status SHA required')
    index,parent=validated_bundle(a.input,a.input_status,a.input_source,a.input_manifest_sha256)
    if parent['job_id']!=spec['job_id'] or parent['protocol_sha256']!=spec['protocol_sha256']:
        raise ValueError('Original complete input job/protocol required')
    chosen=[r for r in index if r['dataset'] in settings['expected_cases']]
    if (settings['expected_cases']!={'kang':16,'baron':4}
            or {d:sum(r['dataset']==d for r in chosen) for d in settings['expected_cases']}!=settings['expected_cases']
            or len({(r['dataset'],r['fold']) for r in chosen})!=20 or settings['real_mixture_label_budget']!=0):
        raise ValueError('All original20 unique biological cases with zero extra mixture labels required')
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'deconvolution-biological-fm-inputs',a.run_id,
        estimated_output_bytes=256*2**20,scratch_bytes=256*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(plan),
            'input_source':a.input_source,'input_manifest_sha256':a.input_manifest_sha256,'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2));saved=[]
    for item in chosen:
        name=item['directory']
        if Path(name).name!=name or name in ['.','..'] or item['calibration_rows']!=0 or item['evaluation_rows']!=1:
            raise ValueError('Exact original one-query, zero-calibration biological axes required')
        folder=a.input/name;original=item['original_case_audit']
        with np.load(folder/'input.npz',allow_pickle=False) as z:
            task=biological_task(sparse.load_npz(folder/'source-counts.npz'),z['source_types'],z['source_groups'],
                z['queries'],z['gene_ids'],dataset=item['dataset'],fold=item['fold'],donor=original['donor'],
                condition=original['condition'],source_donors=original['source_donors'],components=item['components'],
                query_ids=item['query_ids'],seed=settings['seed'])
        destination=output/name;destination.mkdir()
        sparse.save_npz(destination/'counts.npz',task['counts'])
        np.savez_compressed(destination/'task.npz',**{k:v for k,v in task.items() if k not in ['counts','audit']})
        (destination/'audit.json').write_text(json.dumps(task['audit'],indent=2))
        saved.append({'dataset':item['dataset'],'fold':item['fold'],'directory':name,'original_input_directory':name,
                      'source_reference_pools':task['audit']['pure_reference_pools'],'unlabeled_query_rows':1,
                      'inner_validation_donor':task['audit']['inner_validation_donor']})
    (output/'index.json').write_text(json.dumps(saved,indent=2))
    summary={'original_cases':20,'by_dataset':settings['expected_cases'],'real_mixture_training_labels':0,
        'evaluation_truth_loaded':False,'original_queries_and_gene_axes_preserved':True,
        'native_encoding_completed':False,'FM_predictions_completed':False}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.relative_to(output).as_posix():{'size':q.stat().st_size,'sha256':sha256_file(q)}
        for q in output.rglob('*') if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
