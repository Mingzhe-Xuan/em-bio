"""Prune verified redundant model transport parts, retaining the formal publisher asset."""
import json
from pathlib import Path

from emfm.data.download import sha256_file


def prune_assembled_parts(repository,relative_directory,relative_model,asset,backup_proof,preflight,*,require_complete=True):
    root=Path(repository).resolve();directory=Path(relative_directory);model=Path(relative_model)
    if Path.cwd().resolve()!=root or type(require_complete) is not bool:
        raise ValueError('Exact repository working directory and explicit completeness mode required')
    for relative,prefix in ((directory,'cache'),(model,'models')):
        if relative.is_absolute() or '..' in relative.parts or len(relative.parts)<2 or relative.parts[0]!=prefix:
            raise ValueError('Exact relative task cache/model paths required')
        path=root
        for part in relative.parts:
            path=path/part
            if path.is_symlink():raise ValueError('Symlink cache/model paths refused')
        if not path.resolve().is_relative_to(root/prefix):raise ValueError('Resolved task paths must remain in repository scope')
    directory=root/directory;model=root/model;owner=root.stat().st_uid
    if (not directory.is_dir() or directory.stat().st_uid!=owner or not model.is_file()
            or model.stat().st_uid!=owner or model.name!=asset['filename'] or model.name!='model.safetensors'
            or type(asset['size']) is not int or asset['size']<1 or len(asset['sha256'])!=64
            or any(c not in '0123456789abcdef' for c in asset['sha256'])
            or asset.get('publisher_lfs_sha256') not in (None,asset['sha256'])):
        raise ValueError('Owned formal exact publisher model and resource cache required')
    if (backup_proof.get('full_publisher_sha256_verified') is not True
            or backup_proof.get('size')!=asset['size'] or backup_proof.get('sha256')!=asset['sha256']):
        raise ValueError('Independent full local publisher backup proof required')
    identity=lambda p:(p.stat().st_dev,p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns)
    original_model_identity=identity(model)
    if model.stat().st_size!=asset['size'] or sha256_file(model)!=asset['sha256']:
        raise ValueError('Formal retained full publisher model SHA must match')
    manifest=directory/'manifest.json'
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_uid!=owner:
        raise ValueError('Owned regular resource manifest required')
    plan=json.loads(manifest.read_text());manifest_identity=identity(manifest)
    if plan['source_asset']!=asset or type(plan['chunk_bytes']) is not int or plan['chunk_bytes']<1:
        raise ValueError('Exact publisher resource part manifest required')
    offset=0;expected={}
    for index,part in enumerate(plan['parts']):
        size=min(plan['chunk_bytes'],asset['size']-offset)
        if (part['index']!=index or part['offset']!=offset or part['size']!=size or size<=0
                or len(part['sha256'])!=64 or any(c not in '0123456789abcdef' for c in part['sha256'])):
            raise ValueError('Complete canonical contiguous resource manifest required')
        offset+=size;expected[f'part-{index:05d}.bin']=part
    if not expected or offset!=asset['size']:raise ValueError('Manifest must cover entire retained publisher model')
    selected=sorted(directory.glob('part-*.bin'))
    if (not selected or any(p.name not in expected for p in selected)
            or (require_complete and {p.name for p in selected}!=set(expected))):
        raise ValueError('Only explicitly complete or declared subset of canonical formal parts permitted')
    checked=[];identities={}
    for path in selected:
        part=expected[path.name]
        if (path.is_symlink() or not path.is_file() or path.stat().st_uid!=owner
                or path.stat().st_size!=part['size'] or sha256_file(path)!=part['sha256']):
            raise ValueError('Every selected formal part must retain its complete canonical SHA')
        identities[path.name]=identity(path);checked.append({**part,'path':path.relative_to(root).as_posix()})
    result={'parts_directory':directory.relative_to(root).as_posix(),'retained_model':model.relative_to(root).as_posix(),
            'retained_model_size':asset['size'],'retained_model_sha256':asset['sha256'],
            'manifest_sha256':sha256_file(manifest),'require_complete':require_complete,'verified_parts':checked,
            'verified_bytes':sum(p['size'] for p in checked),'local_backup_proof':backup_proof}
    preflight(result)
    if identity(model)!=original_model_identity or identity(manifest)!=manifest_identity:
        raise ValueError('Retained publisher model or manifest changed after preflight')
    for path in selected:
        if path.is_symlink() or identity(path)!=identities[path.name]:
            raise ValueError('Resource part changed after preflight; refuse deletion')
    for path in selected:path.unlink()
    return {**result,'removed_only_verified_formal_parts':True}
