"""Slurm-only complete source/target SHA match and opaque HDF5 adoption."""
import argparse
import json
import os
from pathlib import Path
import stat
import sys
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/lineage-external-sftp-v1.json'))
    parser.add_argument('--staging-receipt',type=Path,required=True);parser.add_argument('--expected-asset-sha256',required=True)
    parser.add_argument('--storage-root',type=Path,required=True);parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual SFTP target finalization requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import fcntl
    import h5py
    from stage import validate_stage
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from lineage_external_acquisition.contract import expression_schema
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started=perf_counter();plan=json.loads(args.plan.read_text(encoding='utf-8'))
    source=json.loads(Path(plan['source_protocol']).read_text())['sources'][plan['source']]
    if plan['source']!='chspctrack' or len(source['assets'])!=1:raise ValueError('Single predeclared public external lineage source required')
    asset=source['assets'][0]
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'lineage-external-sftp',args.run_id,
        estimated_output_bytes=32*1024**2,scratch_bytes=128*1024**2)
    dataset=args.storage_root
    for name in plan['dataset_components']:
        if Path(name).name!=name or name in ('.','..'):raise ValueError('Safe dataset path components required')
        dataset=dataset/name;info=dataset.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode&0o077:raise ValueError('Owned private unlinked staged dataset required')
    if args.staging_receipt.is_symlink() or args.staging_receipt.parent.resolve()!=dataset.resolve() or not args.staging_receipt.is_file() or args.staging_receipt.stat().st_size>16384:
        raise ValueError('Bounded receipt inside the exact owned dataset directory required')
    receipt=json.loads(args.staging_receipt.read_text());basename=validate_stage(receipt,asset,args.expected_asset_sha256)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
        'protocol_sha256':sha256_file(args.plan),'storage':storage,'asset':asset,'expected_source_sha256':args.expected_asset_sha256,
        'source_sha_is_first_observed_not_author_published':True,'expression_values_read':False,'raw_count_units_confirmed':False}
    (output/'config.json').write_text(json.dumps(record,indent=2));(output/'staging-receipt.json').write_text(json.dumps(receipt,indent=2))
    lock=dataset/'.acquisition.lock'
    if lock.is_symlink():raise ValueError('Unlinked task acquisition lock required')
    with lock.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        partial=dataset/basename;target=dataset/asset['name']
        if target.exists() or target.is_symlink():raise FileExistsError('Do not overwrite any existing final external dataset')
        if partial.is_symlink() or not partial.is_file() or partial.stat().st_size!=asset['size']:raise ValueError('Exact complete SFTP temporary file required')
        digest=sha256_file(partial)
        if digest!=args.expected_asset_sha256:raise ValueError('Complete SFTP source and target SHA differ; temporary file retained')
        with h5py.File(partial,'r') as handle:schema=expression_schema(handle)
        (output/'schema.json').write_text(json.dumps(schema,indent=2,allow_nan=False))
        partial.replace(target)
        adoption={'asset':asset,'path':str(target),'size':target.stat().st_size,'sha256':digest,'source_target_sha256_match':True,
            'transport':'sftp','source_sha_is_first_observed_not_author_published':True,'expression_values_read':False,'raw_count_units_confirmed':False}
        (dataset/'sftp-adoption.json').write_text(json.dumps(adoption,indent=2));(output/'asset-receipt.json').write_text(json.dumps(adoption,indent=2))
    complete={**record,'complete':True,'seconds':perf_counter()-started,'dataset_asset':adoption,
        'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(complete,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'seconds':complete['seconds'],'asset_sha256':digest}),flush=True)


if __name__=='__main__':main()
