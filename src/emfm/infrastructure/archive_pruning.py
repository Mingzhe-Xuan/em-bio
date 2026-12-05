"""Remove one backed-up transport ZIP while retaining every verified source."""
import hashlib
import json
from pathlib import Path
import zipfile

from emfm.data.download import sha256_file
from emfm.data.geneformer_embeddings import successful_record


def prune_verified_archive(repository, relative, expected, backup_proof, preflight):
    root=Path(repository).resolve();relative=Path(relative)
    if Path.cwd().resolve()!=root:raise ValueError('Exact repository working directory required')
    if (relative.is_absolute() or '..' in relative.parts or relative.parts[:2]!=('runs','evidence')
            or len(relative.parts)!=4 or relative.name!='full-evidence.zip'):
        raise ValueError('One exact task evidence transport path required')
    target=root/relative
    if target.is_symlink() or not target.resolve().is_relative_to(root/'runs/evidence'):
        raise ValueError('Regular task-owned transport archive required')
    before=target.stat();identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
    if before.st_uid!=root.stat().st_uid:raise ValueError('Archive must belong to the repository owner')
    if (backup_proof.get('whole_archive_sha256_verified') is not True
            or backup_proof.get('all_member_sha256_verified') is not True
            or any(backup_proof.get(k)!=expected[k] for k in ('size','sha256','records','source_commit'))):
        raise ValueError('Exact independently verified complete local backup proof required')
    config,done=successful_record(target.parent)
    bundle=done['bundle']
    if (config['job_id']!=expected['job_id'] or done['job_id']!=expected['job_id']
            or Path(bundle['path']).resolve()!=target.resolve()
            or any(bundle[k]!=expected[k] for k in ('size','sha256','records','source_commit'))
            or before.st_size!=expected['size'] or sha256_file(target)!=expected['sha256']):
        raise ValueError('Exact successful package and full transport identity required')
    with zipfile.ZipFile(target) as archive:
        records=json.loads(archive.read('source-manifest.json'))
        if (len(records)!=expected['records'] or len({r['archive'] for r in records})!=len(records)
                or sorted(archive.namelist())!=sorted([r['archive'] for r in records]+['source-manifest.json'])):
            raise ValueError('Complete unique original source manifest required')
        index=[]
        for row in records:
            name=Path(row['archive']);source=Path(row['source'])
            if (name.is_absolute() or '..' in name.parts or '\\' in row['archive'] or source.is_symlink()
                    or not source.resolve().is_relative_to(root) or source.resolve()==target.resolve()
                    or not source.is_file() or source.stat().st_uid!=root.stat().st_uid
                    or source.stat().st_size!=row['size'] or sha256_file(source)!=row['sha256']):
                raise ValueError('Every original source must remain complete, owned and SHA verified')
            with archive.open(row['archive']) as member:
                digest=hashlib.sha256();size=0
                for block in iter(lambda:member.read(1024**2),b''):digest.update(block);size+=len(block)
            if size!=row['size'] or digest.hexdigest()!=row['sha256']:
                raise ValueError('All archive members must retain exact source bytes')
            index.append({k:row[k] for k in ('archive','size','sha256')})
    canonical=hashlib.sha256(json.dumps(sorted(index,key=lambda r:r['archive']),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if backup_proof.get('canonical_member_index_sha256')!=canonical:
        raise ValueError('Local backup and retained server sources must have the same complete member index')
    result={'archive':relative.as_posix(),'size':expected['size'],'sha256':expected['sha256'],
            'source_commit':expected['source_commit'],'source_records_retained_and_verified':len(records),
            'canonical_member_index_sha256':canonical,'local_backup_proof':backup_proof}
    preflight(result)
    if target.is_symlink() or identity(target.stat())!=identity(before):
        raise ValueError('Transport changed after validation; refuse deletion')
    target.unlink()
    return {**result,'removed_only_transport_archive':True}
