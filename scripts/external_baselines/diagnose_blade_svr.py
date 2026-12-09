"""Slurm-only full original technical-fold SVR initialization transport check."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','input-status','source-cache','archive-cache','rscript','storage-root']:
        p.add_argument('--'+name,type=Path,required=True)
    for name in ['input-source','input-manifest-sha256','case-directory','expected-source','run-id']:
        p.add_argument('--'+name,required=True)
    p.add_argument('--expected-selected-genes',type=int,required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual technical SVR diagnostic requires Slurm and exact source')
    if int(os.environ.get('SLURM_CPUS_PER_TASK','0'))!=12:raise ValueError('Original twelve-worker allocation required')
    import hashlib,importlib,sys,numpy as np
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.external_baselines.providers import Provider
    from emfm.evaluation.external_baselines.advanced import reference_moments
    from emfm.infrastructure.external_baselines.blade_transport import svr_initialization
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    index,_=validated_bundle(a.input,a.input_status,a.input_source,a.input_manifest_sha256)
    items=[r for r in index if r['directory']==a.case_directory]
    if len(items)!=1 or items[0]['dataset']!='cellbench':raise ValueError('One exact original technical fold required')
    item=items[0];folder=a.input/item['directory']
    with np.load(folder/'input.npz',allow_pickle=False) as z:queries=z['queries'].copy();types=z['source_types'].copy()
    source=sparse.load_npz(folder/'source-counts.npz');provider=Provider('blade',a.source_cache,a.archive_cache,a.rscript)
    mean,var,_=reference_moments(source,types,len(item['components']),log_cpm=True)
    if int(np.all(var>0,axis=1).sum())!=a.expected_selected_genes:raise ValueError('Exact diagnosed original source-variable panel required')
    if len(queries)!=len(item['query_ids']):raise ValueError('Every original calibration/query observation required')
    if len(queries)*a.expected_selected_genes*8<=2**20:raise ValueError('The diagnosed full array must exceed the original automatic-memmap threshold')
    seed=int.from_bytes(hashlib.sha256((str(provider.seed)+'|'+item['dataset']+'|'+item['fold']).encode()).digest()[:4],'big')
    np.random.seed(seed);sys.path.insert(0,str(provider.author_root));module=importlib.import_module('Deconvolution.BLADE')
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'external-baseline-resources',a.run_id,
        estimated_output_bytes=8*2**20,scratch_bytes=128*2**20)
    record=dict(source_commit=a.expected_source,job_id=os.environ['SLURM_JOB_ID'],storage=storage,
        input_source=a.input_source,input_manifest_sha256=a.input_manifest_sha256,case_directory=a.case_directory,
        queries=len(queries),selected_genes=a.expected_selected_genes,seed=seed,literal_python=sys.executable,
        evaluation_truth_loaded=False,full_native_SVR_only_not_HPO=True,array_transport='joblib-max-nbytes-none')
    (output/'config.json').write_text(json.dumps(record,indent=2))
    fractions,selected,result=svr_initialization(module.SVR_Initialization,mean,var,queries,workers=12)
    np.savez_compressed(output/'native-SVR-initialization.npz',fractions=fractions,selected_genes=selected)
    (output/'diagnosis.json').write_text(json.dumps(result,indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.name:dict(size=q.stat().st_size,sha256=sha256_file(q)) for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
