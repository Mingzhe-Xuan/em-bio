"""Slurm-only frozen source-validation diagnostics, without any new fits."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('parent-input','parent-status','parent-manifest-sha','parent-status-sha',
                'parent-source','expected-source','storage-root','run-id'):
        p.add_argument('--'+key, required=True)
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Real source trace diagnostics requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:
        raise ValueError('Exact submitted source required')
    import gzip
    from emfm.data.download import sha256_file
    from emfm.evaluation.count_supported_programs.diagnostics import summarize_source_validation
    from emfm.evaluation.program_screen.evaluate import write_json
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),Path(args.storage_root))
    parent=Path(args.parent_input);status=Path(args.parent_status)
    if (parent.is_symlink() or not parent.resolve().is_relative_to(root/'runs'/'deconvolution-count-supported-programs-native')
            or status.is_symlink()):
        raise ValueError('Owned native count-program parent required')
    if sha256_file(parent/'completed.json')!=args.parent_manifest_sha or sha256_file(status)!=args.parent_status_sha:
        raise ValueError('Frozen parent and status hashes required')
    done=json.loads((parent/'completed.json').read_text());terminal=json.loads(status.read_text())
    if (not done['complete'] or terminal['exit_code']!=0 or done['job_id']!=terminal['job_id']
            or done['source_commit']!=terminal['source_commit'] or done['source_commit']!=args.parent_source):
        raise ValueError('Successful exact parent source required')
    if done['protocol_sha256']!=sha256_file(Path('configs/deconvolution-count-supported-programs-v1.json')):
        raise ValueError('Original frozen count-program protocol required')
    for name,info in done['artifacts'].items():
        q=parent/name
        if (Path(name).name!=name or q.is_symlink() or q.stat().st_size!=info['size']
                or sha256_file(q)!=info['sha256']):
            raise ValueError('Every complete parent artifact hash required')
    with gzip.open(parent/'source-validation.jsonl.gz','rt',encoding='utf-8') as stream:
        summary=summarize_source_validation(json.loads(line) for line in stream)
    output,storage=persistent_task_output(Path.cwd(),Path(args.storage_root),'deconvolution-count-program-diagnostics',
                    args.run_id,estimated_output_bytes=2**20,scratch_bytes=64*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],
            'parent_source':args.parent_source,'parent_job_id':done['job_id'],
            'parent_manifest_sha256':args.parent_manifest_sha,'parent_status_sha256':args.parent_status_sha,
            'storage':storage,'new_fits':0}
    write_json(output/'config.json',record);write_json(output/'summary.json',summary)
    write_json(output/'completed.json',{**record,'complete':True,'artifacts':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}})
    print(json.dumps({'complete':True,'output':str(output),**summary}),flush=True)


if __name__=='__main__':main()
