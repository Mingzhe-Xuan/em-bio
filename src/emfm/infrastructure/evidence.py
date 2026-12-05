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


def bundle_pseudomixture_evidence(receipt,target,*,persistent_reserve=0,maximum_payload_bytes=None,compression='stored'):
    receipt=Path(receipt);target=Path(target);plan=json.loads(receipt.read_text())
    if set(plan['jobs'])!={'cellbench','gse220605'} or plan['sequential_gpu'] is not True:
        raise ValueError('Both complete sequential original pseudo-control jobs required')
    if target.exists() or target.is_symlink() or target.with_suffix(target.suffix+'.partial').exists():
        raise FileExistsError('Refuse to overwrite existing evidence or incoming package')
    files={'submission.json':receipt};protocols=set();families=set();publishers=set()
    for dataset,record in plan['jobs'].items():
        root=Path(record['output']);status=Path('logs/job-'+record['job_id']+'-status.json')
        config=json.loads((root/'config.json').read_text());done=json.loads((root/'completed.json').read_text())
        job=json.loads(status.read_text());expected=8 if dataset=='cellbench' else 6
        if (job['exit_code']!=0 or record['source_commit']!=plan['source_commit']
                or job['source_commit']!=plan['source_commit'] or config['commit']!=plan['source_commit']
                or done['commit']!=plan['source_commit'] or job['job_id']!=record['job_id']
                or config['job_id']!=record['job_id'] or done['job_id']!=record['job_id']
                or sha256_file(root/'config.json')!=done['config_sha256'] or config['dataset']!=dataset
                or done['dataset']!=dataset or config['family']!=done['family']
                or config['family'] not in ('raw-expression','geneformer-v1','geneformer-cancer104m')
                or done['eligible_folds']!=expected or root.is_symlink() or not done['artifacts']
                or done['protocol_sha256']!=config['protocol_sha256']):
            raise ValueError('Independent successful matching full8/6 pseudo-control evidence required')
        family=config['family'];families.add(family)
        if family!='raw-expression':
            expected_variant={'geneformer-v1':'Geneformer-V1-10M','geneformer-cancer104m':'Geneformer-V2-104M_CLcancer'}[family]
            if (config['publisher_variant']!=expected_variant or done['publisher_variant']!=expected_variant
                    or config['publisher_manifest_sha256']!=done['publisher_manifest_sha256']
                    or not done.get('native_pseudo_author_replay_verified')
                    or not {'native_pseudo_gate.json','native_pseudo_author_replay.npz','metrics.json'}<=set(done['artifacts'])):
                raise ValueError('Exact native publisher and successful pseudo author replay required')
            native_gate=json.loads((root/'native_pseudo_gate.json').read_text())
            if not native_gate.get('same_token_author_extractor_replay'):
                raise ValueError('Same-token native author-extractor evidence required')
            publishers.add(config['publisher_manifest_sha256'])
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
    if len(families)!=1 or (publishers and len(publishers)!=1) or plan.get('family',next(iter(families))) not in families:
        raise ValueError('Both complete datasets must use the same declared family and publisher')
    return _write_evidence(files,target,persistent_reserve,plan['source_commit'],maximum_payload_bytes,compression=compression)


def bundle_cancer_evidence(receipt,target,*,persistent_reserve=0,maximum_payload_bytes=None):
    receipt=Path(receipt);target=Path(target);plan=json.loads(receipt.read_text())
    expected={'assembly'}|{dataset+'-'+stage for dataset in ('cellbench','gse220605') for stage in ('integration','encoding','readout')}
    if set(plan['jobs']) not in (expected,expected|{'http-recovery'}) or plan['sequential_gpu'] is not True:
        raise ValueError('All seven native/assembly jobs and any declared HTTP source must be complete')
    if target.exists() or target.is_symlink() or target.with_suffix(target.suffix+'.partial').exists():
        raise FileExistsError('Refuse to overwrite existing evidence or incoming package')
    files={'submission.json':receipt,'publisher-assets.json':Path('configs/geneformer-v2-104m-cancer-assets.json'),
        'recovery-plan.json':Path('configs/geneformer-cancer-recovery-v1.json'),
        'parts-manifest.json':Path('cache/gfcancer-durable-v1/parts/manifest.json')}
    publisher_sha='827738139bfed4bafa9d1f3df7c6146da2e3b85f7225076adc32c6eda0ba4357'
    for key,record in plan['jobs'].items():
        root=Path(record['output']);status=Path('logs/job-'+record['job_id']+'-status.json')
        config=json.loads((root/'config.json').read_text());done=json.loads((root/'completed.json').read_text());job=json.loads(status.read_text())
        if (job['exit_code']!=0 or record['source_commit']!=plan['source_commit']
                or job['source_commit']!=plan['source_commit'] or config['commit']!=plan['source_commit']
                or done['commit']!=plan['source_commit'] or job['job_id']!=record['job_id']
                or config['job_id']!=record['job_id'] or done['job_id']!=record['job_id']
                or sha256_file(root/'config.json')!=done['config_sha256'] or root.is_symlink()):
            raise ValueError('Independent successful matching cancer-native source provenance required')
        if key=='http-recovery':
            if (not done['all_part_hashes_verified'] or done['total_parts']!=200 or done['full_model_adopted']
                    or config['parts_manifest_sha256']!=sha256_file(files['parts-manifest.json'])):
                raise ValueError('All exact canonical parts must be verified before native evidence')
        elif key=='assembly':
            if (not done['model']['full_publisher_sha256_verified'] or done['model']['sha256']!=publisher_sha
                    or done['model']['size']!=417571156 or config['asset_manifest_sha256']!=sha256_file(files['publisher-assets.json'])):
                raise ValueError('Exact full cancer publisher model adoption required')
        else:
            dataset,stage=key.rsplit('-',1)
            if config['dataset']!=dataset or config['model_version']!='V2':raise ValueError('Exact cancer-native dataset/version required')
            required=({'native_replay.npz'} if stage=='integration' else
                {'embeddings.npz','axes.npz','loading.json'} if stage=='encoding' else {'metrics.jsonl'})
            if not required<=set(done.get('artifacts',{})):raise ValueError('Complete declared native evidence artifacts required')
            if stage=='readout':
                if done['eligible_folds']!=(8 if dataset=='cellbench' else 6):raise ValueError('Both full original8/6 readouts required')
            else:
                if config['asset_manifest_sha256']!=sha256_file(files['publisher-assets.json']):raise ValueError('Exact native publisher identity required')
                if stage=='integration' and not done['native_loader_replay_verified']:raise ValueError('Native author-loader replay required')
                if stage=='encoding' and not done['native_replay_verified']:raise ValueError('Full native-encoding replay required')
        files[key+'/job-status.json']=status;files[key+'/config.json']=root/'config.json';files[key+'/completed.json']=root/'completed.json'
        for name,asset in done.get('artifacts',{}).items():
            relative=Path(name)
            if relative.is_absolute() or '..' in relative.parts or '\\' in name or name in ('config.json','completed.json'):
                raise ValueError('Safe unique native source artifact paths required')
            path=root/relative
            if (not path.resolve().is_relative_to(root.resolve()) or path.is_symlink()
                    or path.stat().st_size!=asset['size'] or sha256_file(path)!=asset['sha256']):
                raise ValueError('Complete native artifact size and SHA required')
            files[key+'/'+relative.as_posix()]=path
    return _write_evidence(files,target,persistent_reserve,plan['source_commit'],maximum_payload_bytes)


def _write_evidence(files,target,persistent_reserve,source_commit,maximum_payload_bytes=None,*,compression='stored'):
    if compression not in ('stored','deflate'):raise ValueError('Explicit supported lossless archive compression required')
    records=[{'archive':name,'source':str(path.resolve()),'size':path.stat().st_size,'sha256':sha256_file(path)}
        for name,path in files.items()]
    if maximum_payload_bytes is not None and (type(maximum_payload_bytes) is not int or maximum_payload_bytes<1
            or sum(r['size'] for r in records)>maximum_payload_bytes):
        raise ValueError('Actual source payload exceeds the bounded output reservation')
    if (type(persistent_reserve) is not int or persistent_reserve<0
            or shutil.disk_usage(target.parent).free<persistent_reserve+2*sum(r['size'] for r in records)+64*1024**2):
        raise ValueError('Sufficient output-filesystem scratch above the declared reserve required')
    incoming=target.with_suffix(target.suffix+'.partial')
    method=zipfile.ZIP_STORED if compression=='stored' else zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(incoming,'x',compression=method,compresslevel=6 if compression=='deflate' else None,allowZip64=True) as archive:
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
        'records':len(records),'source_commit':source_commit,'scientific_adoption_requires_full_sftp':True,
        'compression':compression}
