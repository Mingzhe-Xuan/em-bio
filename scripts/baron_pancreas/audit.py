"""Slurm-only integrity audit of the official independent pancreas archive."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/deconvolution-baron-audit-v1.json'))
    parser.add_argument('--archive',type=Path,required=True);parser.add_argument('--download-receipt',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True);parser.add_argument('--run-id',required=True);parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual independent pancreas audit requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    from scipy import sparse
    from emfm.data.baron_pancreas import audit_baron_archive
    from emfm.data.download import sha256_file
    from emfm.evaluation.program_screen.evaluate import write_json
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),args.storage_root);plan=json.loads(args.plan.read_text())
    for path in [args.archive,args.download_receipt]:
        if path.is_symlink() or not path.resolve().is_relative_to(root/'datasets'/'baron-pancreas-v1'):raise ValueError('Owned immutable acquisition input required')
    receipt=json.loads(args.download_receipt.read_text())
    if receipt['returncode']!=0 or receipt['source_url']!=plan['source_url'] or receipt['file_bytes']!=args.archive.stat().st_size:raise ValueError('Successful official source download receipt required')
    source_sha=sha256_file(args.archive)
    counts,metadata,genes,audit=audit_baron_archive(args.archive,plan)
    if source_sha!=sha256_file(args.archive):raise ValueError('Archive changed during audit')
    archive=args.archive
    if archive.name.endswith('.download.part'):
        formal=archive.with_name('GSE84133_RAW.tar')
        if formal.exists():raise FileExistsError('Existing formal archive must not be overwritten')
        archive.replace(formal);archive=formal
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'deconvolution-baron-audit',args.run_id,estimated_output_bytes=128*2**20,scratch_bytes=512*2**20)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,'protocol_sha256':sha256_file(args.plan),'storage':storage,
        'source_archive_sha256':source_sha,'source_archive_bytes':archive.stat().st_size,'source_archive_filename':archive.name,'source_fingerprint_first_observed_not_provider_published':True}
    write_json(output/'config.json',record);sparse.save_npz(output/'counts-cells-by-genes.npz',counts)
    metadata.to_csv(output/'metadata.csv.gz',index=False,compression='gzip');write_json(output/'genes.json',genes);write_json(output/'audit.json',{**audit,'source_archive_sha256':source_sha})
    completed={**record,'complete':True,'data_ready':audit['ready_for_conditional_RNA_source_benchmark'],
        'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    write_json(output/'completed.json',completed)
    print(json.dumps({'complete':True,'output':str(output),'audit':audit,'source_archive_sha256':source_sha}),flush=True)


if __name__=='__main__':main()
