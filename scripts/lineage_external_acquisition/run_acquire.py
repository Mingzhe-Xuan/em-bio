"""Slurm-only author-versioned cHSPCTrack acquisition and HDF5 schema probe."""
import argparse
import json
import os
from pathlib import Path
import stat
import subprocess
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/lineage-external-acquisition-v1.json'))
    parser.add_argument('--storage-root',type=Path,required=True);parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual external lineage acquisition requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import fcntl
    import h5py
    from contract import response_contract,resume_offset,expression_schema
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started=perf_counter();plan=json.loads(args.plan.read_text(encoding='utf-8'))
    sources=json.loads(Path(plan['source_protocol']).read_text());assets=sources['sources'][plan['source']]['assets']
    if plan['source']!='chspctrack' or len(assets)!=1:raise ValueError('Single predeclared external author resource required')
    asset=assets[0]
    if asset['url']!='https://chspctrack.s3.amazonaws.com/cHSPCTrack/cells_with_clone_info.h5ad' or asset['name']!='cells.h5ad':raise ValueError('Exact author-public resource only')
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'lineage-external-acquisition',args.run_id,
        estimated_output_bytes=asset['size']+32*1024**2,scratch_bytes=128*1024**2)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,'asset':asset,
        'protocol_sha256':sha256_file(args.plan),'source_protocol_sha256':sha256_file(Path(plan['source_protocol'])),
        'storage':storage,'expression_values_read':False,'raw_count_units_confirmed':False}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    dataset=args.storage_root
    for component in plan['dataset_components']:
        if Path(component).name!=component or component in ('.','..'):raise ValueError('Safe owned dataset path components required')
        dataset=dataset/component
        if not dataset.exists() and not dataset.is_symlink():dataset.mkdir(mode=0o700)
        info=dataset.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode&0o077:raise ValueError('Owned private unlinked dataset directory required')
    lock_path=dataset/'.acquisition.lock';marker_path=dataset/'version-pinned-acquisition.json'
    if lock_path.is_symlink() or marker_path.is_symlink():raise ValueError('Unlinked task acquisition state required')
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if marker_path.exists():marker=json.loads(marker_path.read_text())
        else:
            if any(path!=lock_path for path in dataset.iterdir()):raise ValueError('Refuse preexisting unowned acquisition contents')
            marker={'asset':asset,'prefix_bytes':0,'prefix_sha256':None,'state':'empty'}
        if marker['asset']!=asset:raise ValueError('Do not mix author asset versions')
        def save_marker():
            temporary=marker_path.with_name(marker_path.name+'.tmp')
            temporary.write_text(json.dumps(marker,indent=2));temporary.replace(marker_path)
        marker.update(last_source_commit=args.expected_source,last_job_id=os.environ['SLURM_JOB_ID']);save_marker()
        base=['curl','--disable','--noproxy','*','--fail','--silent','--show-error','--connect-timeout',str(plan['connect_timeout']),
            '--header','If-Match: '+asset['etag']]
        head=output/'head.headers';head_result=subprocess.run(base+['--head','--max-time','30','--dump-header',str(head),
            '--output',os.devnull,'--write-out','%{http_code}',asset['url']],capture_output=True,text=True)
        (output/'head.stderr').write_text(head_result.stderr);head_result.check_returncode()
        health=response_contract(head.read_text(encoding='latin-1'),asset)
        (output/'network-health.json').write_text(json.dumps({**health,'direct_compute_node_path':True},indent=2))
        print('DIRECT_COMPUTE_HEAD_VERIFIED '+json.dumps(health),flush=True)
        path=dataset/asset['name'];partial=path.with_name(path.name+'.download.part');reused=path.exists()
        if reused:
            if path.is_symlink() or not path.is_file() or path.stat().st_size!=asset['size'] or marker.get('final_sha256')!=sha256_file(path):raise ValueError('Existing final asset lacks exact recorded observed SHA')
        else:
            offset=resume_offset(partial,marker,asset,sha256_file)
            if offset<asset['size']:
                headers=output/'download.headers';errors=output/'download.stderr'
                command=base+['--max-time',str(plan['transfer_max_time']),'--retry',str(plan['transient_retries']),
                    '--retry-delay','2','--retry-max-time',str(plan['retry_max_time']),'--continue-at','-',
                    '--max-filesize',str(asset['size']),'--dump-header',str(headers),'--output',str(partial),
                    '--write-out','%{http_code}|%{size_download}|%{time_total}',asset['url']]
                print('DOWNLOAD_STARTED '+json.dumps({'offset':offset,'expected_bytes':asset['size'],'version':asset['etag']}),flush=True)
                with errors.open('wb') as error_stream:transfer=subprocess.run(command,stdout=subprocess.PIPE,stderr=error_stream)
                (output/'download-statistics.txt').write_bytes(transfer.stdout)
                contract_error=None
                try:response=response_contract(headers.read_text(encoding='latin-1'),asset,offset)
                except (OSError,ValueError) as error:contract_error=str(error);response=None
                marker.update(prefix_bytes=partial.stat().st_size if partial.is_file() else 0,
                    prefix_sha256=sha256_file(partial) if partial.is_file() else None,
                    state='partial_from_verified_response' if response else 'quarantine_unverified_response',
                    last_download_exit=transfer.returncode,response_contract_error=contract_error)
                save_marker()
                if transfer.returncode:raise RuntimeError('Direct download failed; source/version/prefix SHA and diagnostics retained')
                if response is None:raise ValueError('Downloaded response violates author version/range contract: '+contract_error)
                if not partial.is_file() or partial.stat().st_size!=asset['size']:raise ValueError('Exact complete byte size required')
                (output/'response-contract.json').write_text(json.dumps(response,indent=2))
            with h5py.File(partial,'r') as handle:schema=expression_schema(handle)
            digest=sha256_file(partial);marker.update(state='validated_opaque_asset',prefix_bytes=asset['size'],prefix_sha256=digest)
            save_marker();partial.replace(path);marker.update(final_sha256=digest,state='adopted_opaque_asset');save_marker()
        with h5py.File(path,'r') as handle:schema=expression_schema(handle)
        (output/'schema.json').write_text(json.dumps(schema,indent=2,allow_nan=False))
        receipt={'asset':asset,'path':str(path),'size':path.stat().st_size,'sha256':sha256_file(path),
            'checksum_is_first_observed_not_author_published':True,'existing_final_revalidated':reused,
            'expression_values_read':False,'raw_count_units_confirmed':False}
        (output/'asset-receipt.json').write_text(json.dumps(receipt,indent=2))
    complete={**record,'complete':True,'seconds':perf_counter()-started,'dataset_asset':receipt,
        'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(complete,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'seconds':complete['seconds'],'asset_sha256':receipt['sha256']}),flush=True)


if __name__=='__main__':main()
