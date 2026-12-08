"""Resolve terminal checksums only for a previously frozen producer identity."""
import hashlib
import json
from pathlib import Path


def resolve_formal(spec):
    if set(spec)!=set(['directory','status','source','job_id']):
        raise ValueError('Exactly the predeclared formal directory/status/source/job identity required')
    folder,status=Path(spec['directory']),Path(spec['status']);manifest=folder/'completed.json'
    if folder.is_symlink() or status.is_symlink() or manifest.is_symlink():raise ValueError('Original regular terminal files required')
    done=json.loads(manifest.read_text());terminal=json.loads(status.read_text())
    if (terminal['exit_code']!=0 or done.get('complete') is not True
            or terminal['job_id']!=spec['job_id'] or done['job_id']!=spec['job_id']
            or terminal['source_commit']!=spec['source'] or done['source_commit']!=spec['source']
            or done.get('diagnostic_only') is not False):
        raise ValueError('Exact successful previously declared formal producer required')
    return {**spec,'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
            'status_sha256':hashlib.sha256(status.read_bytes()).hexdigest()}
