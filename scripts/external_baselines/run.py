"""Slurm-only external method runs on the complete original data bundle."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['count-pooled-squarem','emixed-rna','dwls-author-python','dwls-mean-cpm','epic','epic-variance',
                                    'rna-sieve','blade','bayesprism','bayesprism-full-rna','blend-emmap-core','dcq-relative','dcq-positive-adaptation','mead-core',
                                    'blend-emmap-full-rna','blend-default-full-rna','mead-native-weighted',
                                    'buddi-author-core',
                                    'geneformer-v1-nnls','geneformer-cancer104m-nnls','state600m-nnls','state100m-nnls'],required=True)
    p.add_argument('--dataset',choices=['all','kang','baron','cellbench','gse220605'],default='all')
    p.add_argument('--save-error-tracebacks',action='store_true')
    p.add_argument('--blade-in-memory-joblib',action='store_true')
    for name in ['input','input-status','source-cache','archive-cache','rscript','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['input-source','input-manifest-sha256','run-id','expected-source']:p.add_argument('--'+name,required=True)
    args=p.parse_args()
    if args.blade_in_memory_joblib and args.method!='blade':
        p.error('The in-memory array transport option applies only to native BLADE')
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=args.expected_source:
        p.error('Real external baseline evaluation requires Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.external_baselines.providers import Provider
    from emfm.evaluation.external_baselines.study import run
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    index,parent=validated_bundle(args.input,args.input_status,args.input_source,args.input_manifest_sha256)
    provider=Provider(args.method,args.source_cache,args.archive_cache,args.rscript)
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'external-baseline-runs',args.run_id,
                                          estimated_output_bytes=128*2**20,scratch_bytes=512*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'storage':storage,'method':args.method,
            'input_source':args.input_source,'input_job':parent['job_id'],'input_manifest_sha256':args.input_manifest_sha256,
            'protocol_sha256':sha256_file(Path(__file__).resolve().parents[2]/'configs/external-baselines-v1.json')}
    if args.save_error_tracebacks:record['exception_tracebacks_requested']=True
    if args.blade_in_memory_joblib:record['array_transport']='joblib-max-nbytes-none; original native worker and fitting settings unchanged'
    (output/'config.json').write_text(json.dumps(record,indent=2))
    datasets=['kang','baron','cellbench','gse220605'] if args.dataset=='all' else [args.dataset]
    if args.blade_in_memory_joblib:
        from emfm.infrastructure.external_baselines.blade_transport import in_memory
        summary=in_memory(run,args.input,index,provider,output,datasets,save_error_tracebacks=args.save_error_tracebacks)
    else:
        summary=run(args.input,index,provider,output,datasets,save_error_tracebacks=args.save_error_tracebacks)
    if args.method=='count-pooled-squarem':
        expected={'cellbench':.0761697204,'gse220605':.0191257779}
        for r in summary['metrics']:
            if r['dataset'] in expected and (r['RMSE'] is None or abs(r['RMSE']-expected[r['dataset']])>1e-7):
                raise RuntimeError('Original pooled-count baseline did not replay; output retained')
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.relative_to(output).as_posix():{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.rglob('*') if q.is_file()}},indent=2))
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
