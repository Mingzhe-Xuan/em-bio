"""Slurm-only immutable-source and RNA channel schema audit."""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/rna-age-data-probe-v1.json'))
    parser.add_argument('--storage-root',type=Path,required=True);parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual data audit requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    from emfm.data.download import sha256_file
    from emfm.data.rna_age import audit_h5ad,audit_tsv_pair
    from emfm.data.rna_age.source import verified_source
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started=time.monotonic();plan=json.loads(args.plan.read_text())
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'rna-age-data-probe',args.run_id,estimated_output_bytes=2*2**20,scratch_bytes=8*2**30)
    record={'job_id':os.environ['SLURM_JOB_ID'],'source_commit':args.expected_source,'protocol_sha256':sha256_file(args.plan),'protocol':plan,'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    namespace=args.storage_root/'datasets'/plan['dataset_namespace'];paths={};provenance={}
    for asset in plan['assets']:
        paths[asset['id']],provenance[asset['id']]=verified_source(namespace,asset,max_uncompressed_bytes=plan['max_uncompressed_bytes_per_asset'])
        if 'first_probe_source_sha256' in plan and provenance[asset['id']]['source']['source_sha256']!=plan['first_probe_source_sha256'][asset['id']]:raise ValueError('Source differs from independently adopted first-probe digest')
        (output/'source-provenance.json').write_text(json.dumps(provenance,indent=2))
    audits={}
    for name,function in [
        ('bone-marrow',lambda:audit_tsv_pair(paths['bm-new'],paths['bm-total'])),
        ('p7-cortex',lambda:audit_h5ad(paths['p7-h5ad'],relations=plan['h5ad_candidate_relations'],max_nnz=plan['max_sparse_nonzeros']))]:
        before=time.monotonic()
        try:audits[name]={'completed':True,'audit':function()}
        except (ValueError,KeyError,OSError) as error:audits[name]={'completed':False,'error':type(error).__name__+': '+str(error)}
        audits[name]['seconds']=time.monotonic()-before
        (output/(name+'-audit.json')).write_text(json.dumps(audits[name],indent=2,allow_nan=False))
    summary={'source_assets':len(provenance),'all_source_full_SHA_gzip_passed':True,'audits':audits,
        'benchmark_ready':False,'seconds':time.monotonic()-started,'no_model_fit':True}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    completed={**record,'complete':True,'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'all_source_full_SHA_gzip_passed':True,
        'audits_completed':{key:value['completed'] for key,value in audits.items()},'seconds':summary['seconds'],'benchmark_ready':False}),flush=True)


if __name__=='__main__':main()
