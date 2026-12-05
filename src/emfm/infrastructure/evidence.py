"""Verify complete platform-stress evidence and package opaque files for SFTP."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from emfm.data.download import sha256_file


def bundle_platform_evidence(receipt,target,*,persistent_reserve=0):
    receipt=Path(receipt);target=Path(target);plan=json.loads(receipt.read_text())
    expected={'classical','state-se600m','state-se100m','geneformer-v1'}
    if (set(plan['jobs'])!=expected or plan['trained_cases_per_family']!=80 or plan['target_folds_per_family']!=160):
        raise ValueError('All four declared full80/160 source jobs required')
    if target.exists() or target.is_symlink() or target.with_suffix(target.suffix+'.partial').exists():
        raise FileExistsError('Refuse to overwrite existing evidence or incoming package')
    files={'submission.json':receipt}
    for family,record in plan['jobs'].items():
        root=Path(record['output']);status=Path('logs/job-'+record['job_id']+'-status.json')
        config=json.loads((root/'config.json').read_text());done=json.loads((root/'completed.json').read_text())
        job=json.loads(status.read_text())
        if (job['exit_code']!=0 or job['source_commit']!=plan['source_commit'] or config['commit']!=plan['source_commit']
                or done['commit']!=plan['source_commit'] or job['job_id']!=record['job_id']
                or config['job_id']!=record['job_id'] or done['job_id']!=record['job_id']
                or sha256_file(root/'config.json')!=done['config_sha256'] or done['family']!=family
                or done['trained_cases']!=80 or done['target_folds']!=160
                or config['protocol_sha256']!=plan['protocol_sha256'] or root.is_symlink()
                or not done['artifacts']):
            raise ValueError('Independent successful matching complete source evidence required')
        files[family+'/job-status.json']=status
        files[family+'/config.json']=root/'config.json';files[family+'/completed.json']=root/'completed.json'
        for name,asset in done['artifacts'].items():
            relative=Path(name)
            if relative.is_absolute() or '..' in relative.parts or '\\' in name or name in ('config.json','completed.json'):
                raise ValueError('Safe unique relative source artifacts required')
            path=root/relative
            if (not path.resolve().is_relative_to(root.resolve()) or path.is_symlink()
                    or path.stat().st_size!=asset['size'] or sha256_file(path)!=asset['sha256']):
                raise ValueError('Exact full artifact size and SHA required')
            files[family+'/'+relative.as_posix()]=path
    return _write_evidence(files,target,persistent_reserve,plan['source_commit'])


def bundle_pseudomixture_evidence(receipt,target,*,persistent_reserve=0):
    receipt=Path(receipt);target=Path(target);plan=json.loads(receipt.read_text())
    if set(plan['jobs'])!={'cellbench','gse220605'} or plan['sequential_gpu'] is not True:
        raise ValueError('Both complete sequential original pseudo-control jobs required')
    if target.exists() or target.is_symlink() or target.with_suffix(target.suffix+'.partial').exists():
        raise FileExistsError('Refuse to overwrite existing evidence or incoming package')
    files={'submission.json':receipt};protocols=set()
    for dataset,record in plan['jobs'].items():
        root=Path(record['output']);status=Path('logs/job-'+record['job_id']+'-status.json')
        config=json.loads((root/'config.json').read_text());done=json.loads((root/'completed.json').read_text())
        job=json.loads(status.read_text());expected=8 if dataset=='cellbench' else 6
        if (job['exit_code']!=0 or record['source_commit']!=plan['source_commit']
                or job['source_commit']!=plan['source_commit'] or config['commit']!=plan['source_commit']
                or done['commit']!=plan['source_commit'] or job['job_id']!=record['job_id']
                or config['job_id']!=record['job_id'] or done['job_id']!=record['job_id']
                or sha256_file(root/'config.json')!=done['config_sha256'] or config['dataset']!=dataset
                or done['dataset']!=dataset or config['family']!='raw-expression' or done['family']!='raw-expression'
                or done['eligible_folds']!=expected or root.is_symlink() or not done['artifacts']
                or done['protocol_sha256']!=config['protocol_sha256']):
            raise ValueError('Independent successful matching full8/6 pseudo-control evidence required')
        protocols.add(config['protocol_sha256'])
        files[dataset+'/job-status.json']=status
        files[dataset+'/config.json']=root/'config.json';files[dataset+'/completed.json']=root/'completed.json'
        for name,asset in done['artifacts'].items():
            relative=Path(name)
            if relative.is_absolute() or '..' in relative.parts or '\\' in name or name in ('config.json','completed.json'):
                raise ValueError('Safe unique relative source artifacts required')
            path=root/relative
            if (not path.resolve().is_relative_to(root.resolve()) or path.is_symlink()
                    or path.stat().st_size!=asset['size'] or sha256_file(path)!=asset['sha256']):
                raise ValueError('Exact full pseudo artifact size and SHA required')
            files[dataset+'/'+relative.as_posix()]=path
    if len(protocols)!=1:raise ValueError('Both datasets must use the same frozen pseudo protocol')
    return _write_evidence(files,target,persistent_reserve,plan['source_commit'])


def _write_evidence(files,target,persistent_reserve,source_commit):
    records=[{'archive':name,'source':str(path.resolve()),'size':path.stat().st_size,'sha256':sha256_file(path)}
        for name,path in files.items()]
    if (type(persistent_reserve) is not int or persistent_reserve<0
            or shutil.disk_usage(target.parent).free<persistent_reserve+2*sum(r['size'] for r in records)+64*1024**2):
        raise ValueError('Sufficient output-filesystem scratch above the declared reserve required')
    incoming=target.with_suffix(target.suffix+'.partial')
    with zipfile.ZipFile(incoming,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
        for record in records:
            digest=hashlib.sha256();size=0
            with files[record['archive']].open('rb') as source,archive.open(record['archive'],'w') as destination:
                for block in iter(lambda:source.read(1024**2),b''):
                    destination.write(block);digest.update(block);size+=len(block)
            if size!=record['size'] or digest.hexdigest()!=record['sha256']:
                raise ValueError('Source changed during evidence packaging; partial is not adopted')
        archive.writestr('source-manifest.json',json.dumps(records,indent=2))
    # Exclusive publication: a concurrently created formal name is never overwritten.
    import os
    os.link(incoming,target);incoming.unlink()
    return {'path':str(target.resolve()),'size':target.stat().st_size,'sha256':sha256_file(target),
        'records':len(records),'source_commit':source_commit,'scientific_adoption_requires_full_sftp':True}
