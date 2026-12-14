"""Build one small SFTP evidence bundle after sealed evaluation, under Slurm."""
import argparse,json,os,tarfile
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--input-job',required=True);p.add_argument('--input-source',required=True)
    p.add_argument('--extra',type=Path);p.add_argument('--extra-job');p.add_argument('--extra-source')
    p.add_argument('--include-clinical-provenance',action='store_true')
    p.add_argument('--normalize-warm-boundary',action='store_true');a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Slurm packaging required')
    from emfm.evaluation.music2_baseline.study import validate_parent,digest,seal,write
    manifest=validate_parent(a.input,digest(a.input/'completed.json'))
    if manifest['job_id']!=a.input_job or manifest['source_commit']!=a.input_source or manifest['kind'] not in ['collection','collection-main']:
        raise ValueError('Exact submitted collection producer required')
    extra=None
    if any(v is not None for v in [a.extra,a.extra_job,a.extra_source]):
        if not all(v is not None for v in [a.extra,a.extra_job,a.extra_source]):raise ValueError('Exact extra producer tuple required')
        extra=validate_parent(a.extra,digest(a.extra/'completed.json'))
        if extra['job_id']!=a.extra_job or extra['source_commit']!=a.extra_source or extra['kind']!='matched-efficiency':
            raise ValueError('Exact matched-efficiency producer required')
    audit=json.loads((a.input/'producer-audit.json').read_text());receipts={}
    if extra is not None:audit.append({'job_id':a.extra_job,'source_commit':a.extra_source})
    for row in audit+[{'job_id':a.input_job,'source_commit':a.input_source}]:
        path=Path('logs/job-'+row['job_id']+'-status.json');r=json.loads(path.read_text())
        if r['source_commit']!=row['source_commit']:raise ValueError('Every original source-specific receipt required')
        receipts[row['job_id']]={'raw_utf8':path.read_text(),'sha256':digest(path)}
    a.output.mkdir(parents=True,exist_ok=False);write(a.output/'receipts.json',receipts)
    normalized=None
    if a.normalize_warm_boundary:
        if extra is None:raise ValueError('Source-pinned primary matched timing required for common boundary')
        from emfm.evaluation.music_major.analysis import common_warm_boundary
        normalized=common_warm_boundary(json.loads((a.extra/'summary.json').read_text()),json.loads((a.extra/'measurements.json').read_text()))
        write(a.output/'matched-efficiency-normalized.json',normalized)
    archive=a.output/'collection-results.tar.gz'
    clinical=[]
    if a.include_clinical_provenance:
        for row in audit:
            if row.get('kind')=='clinical' and row.get('completed'):
                root=Path(row['output']);m=validate_parent(root,row['manifest_sha256'])
                if m['job_id']!=row['job_id'] or m['source_commit']!=row['source_commit']:raise ValueError('Clinical source pin mismatch')
                clinical.append((row['job_id'],root))
    with tarfile.open(archive,'w:gz',compresslevel=6) as tar:
        for name in ['completed.json',*manifest['artifacts']]:
            if '/' in name or Path(name).is_absolute():raise ValueError('Compact root-level evaluation artifacts only')
            tar.add(a.input/name,arcname='collection/'+name,recursive=False)
        tar.add(a.output/'receipts.json',arcname='receipts.json',recursive=False)
        if normalized is not None:tar.add(a.output/'matched-efficiency-normalized.json',arcname='matched-efficiency-normalized.json',recursive=False)
        if extra is not None:
            for name in ['completed.json','summary.json','measurements.json','preflight.json']:
                tar.add(a.extra/name,arcname='matched-efficiency/'+name,recursive=False)
        for job,root in clinical:
            for name in ['completed.json','fit-summary.json']:
                tar.add(root/name,arcname='clinical-provenance/'+job+'/'+name,recursive=False)
    seal(a.output,{'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
        'kind':'transfer','collection_job':a.input_job,'collection_source':a.input_source,
        'collection_manifest_sha256':digest(a.input/'completed.json'),'receipt_count':len(receipts),
        'matched_manifest_sha256':digest(a.extra/'completed.json') if extra is not None else None,
        'clinical_provenance_producers':len(clinical),'common_warm_query_boundary':normalized is not None})
    print('SMALL_EVIDENCE_BUNDLE_COMPLETE',archive.stat().st_size,flush=True)


if __name__=='__main__':main()
