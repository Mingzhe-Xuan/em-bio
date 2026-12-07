"""Slurm-only bounded prefix diagnostics; no matrix fitting or target-error tuning."""
import argparse
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--storage-root',type=Path,required=True);parser.add_argument('--run-id',required=True);parser.add_argument('--expected-source',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual diagnostic requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import gzip
    import hashlib
    import json
    from emfm.evaluation.coherent_reference_cone.diagnostic import summarize_fit_records
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),args.storage_root);output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-coherent-diagnostic',args.run_id,estimated_output_bytes=4*2**20,scratch_bytes=64*2**20)
    parents=[]
    for dataset in ['kang-baron','cellbench','gse220605']:
        receipt=Path('logs/deconvolution-coherent-cone-'+dataset+'-v1-submission.json');r=json.loads(receipt.read_text());category='deconvolution-coherent-reference-cone' if dataset=='kang-baron' else 'deconvolution-coherent-cone-native'
        folder=root/'runs'/category/('fixed-benchmark-coherent-cone-'+dataset+'-v1');cfg=folder/'config.json';config=json.loads(cfg.read_text())
        if folder.is_symlink() or r['source']!='5fc4df9283dbe52cddffaa6dce321682fb3fadd2' or config['source_commit']!=r['source'] or config['job_id']!=r['job_id']:raise ValueError('Original own producer/source required')
        records=[];digest=hashlib.sha256();prefix_incomplete=False
        try:
            with gzip.open(folder/'fit-traces.jsonl.gz','rt',encoding='utf-8') as stream:
                for line in stream:
                    records.append(json.loads(line));digest.update(line.encode())
                    if len(records)==(24 if dataset=='kang-baron' else 200):break
        except EOFError:prefix_incomplete=True
        summary=summarize_fit_records(records)
        parents.append({'dataset':dataset,'job_id':r['job_id'],'producer_source':r['source'],'producer_config_sha256':sha256_file(cfg),
            'receipt_sha256':sha256_file(receipt),'prefix_uncompressed_sha256':digest.hexdigest(),'bounded_prefix':True,'gzip_inflight_suffix_incomplete':prefix_incomplete,**summary})
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'storage':storage,'new_fits':0,'parents':parents}
    (output/'summary.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    done={**record,'complete':True,'artifacts':{'summary.json':{'size':(output/'summary.json').stat().st_size,'sha256':sha256_file(output/'summary.json')}}}
    (output/'completed.json').write_text(json.dumps(done,indent=2,allow_nan=False));print(json.dumps(record),flush=True)


if __name__=='__main__':main()
