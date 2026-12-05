"""Record harmless standalone audit additions without relabeling queued executions."""
import hashlib
import json
from pathlib import Path
import subprocess


def compare_scientific_manifests(base,candidate,allowed_additions):
    changed=[p for p,value in base.items() if candidate.get(p)!=value]
    added=set(candidate)-set(base)
    if not base or changed or not added<=set(allowed_additions):
        raise ValueError('Every existing scientific file must be identical; only declared standalone additions allowed')
    digest=hashlib.sha256(json.dumps(base,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'all_existing_scientific_files_identical':True,'existing_files':len(base),
            'base_scientific_manifest_sha256':digest,'added_scientific_files':sorted(added)}


def _manifest(repository,commit):
    if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit):raise ValueError('Full literal Git commit required')
    data=subprocess.check_output(['git','-C',str(repository),'ls-tree','-r','-z','--full-tree',commit]);result={}
    for entry in data.split(b'\0'):
        if not entry:continue
        meta,name=entry.split(b'\t',1);path=name.decode();mode,kind,blob=meta.decode().split()
        value=Path(path)
        if ((value.parts[0] in ('src','scripts','configs') and value.suffix.lower() in ('.py','.r','.sh','.json','.yaml','.yml','.toml','.ini','.cfg','.txt'))
                or path in ('pyproject.toml','requirements.txt')):
            if kind!='blob' or mode=='120000':raise ValueError('Regular tracked scientific files required')
            result[path]=blob
    return result


def prove_standalone_additions(repository,base_commit,execution_commit,allowed_additions):
    result=compare_scientific_manifests(_manifest(repository,base_commit),_manifest(repository,execution_commit),allowed_additions)
    return {**result,'submitted_source_commit':base_commit,'admitted_execution_commit':execution_commit,
        'allowed_standalone_additions':sorted(allowed_additions),
        'scope':'Existing scientific Git blobs are identical; declared new audit files are unreferenced by queued entrypoints. This is not general program equivalence. Original submission receipts stay unchanged; every job retains its actual execution commit and native/data/publisher gates.'}
