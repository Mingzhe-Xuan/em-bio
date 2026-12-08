import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def validate_resource_store(directory):
    """Opaque SFTP payloads must match the complete publisher-checked manifest."""
    root=Path(directory)
    manifest=json.loads((root/'resource-manifest.json').read_text())
    if manifest.get('schema_version')!=1 or not manifest.get('publisher_hashes_verified') or not manifest.get('files'):
        raise ValueError('Publisher-verified resource manifest required')
    for name,a in manifest['files'].items():
        p=root/name
        if not p.resolve().is_relative_to(root.resolve()) or p.is_symlink() or p.stat().st_size!=a['size']:
            raise ValueError('Safe exact offline resource size required')
        digest=hashlib.sha256()
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(2**20),b''):digest.update(block)
        if digest.hexdigest()!=a['sha256']:raise ValueError('Every offline resource publisher SHA256 required')
    return manifest


def apt_records(text):
    records=[]
    for paragraph in text.strip().split('\n\n'):
        a={}
        for line in paragraph.splitlines():
            if line and not line[0].isspace() and ': ' in line:
                key,value=line.split(': ',1);a[key]=value
        if not a.get('Package','').startswith(('r-cran-','r-bioc-','r-base-core','libblas3','liblapack3')):continue
        if not {'Filename','Size','SHA256','Version'}<=a.keys():continue
        path=Path(a['Filename'])
        if path.is_absolute() or '..' in path.parts or not re.fullmatch('[0-9a-f]{64}',a['SHA256']):
            raise ValueError('Safe exact vendor filename and SHA256 required')
        records.append({'package':a['Package'],'version':a['Version'],'filename':a['Filename'],
                        'size':int(a['Size']),'sha256':a['SHA256'],'depends':a.get('Depends','')})
    return records


def ensure_venv(target,kind):
    target=Path(target)
    if target.is_symlink():raise ValueError('Task environment must not be a symlink')
    if not target.exists():
        cmd=['/usr/bin/python3','-m','venv','--without-pip',str(target)]
        subprocess.run(cmd,check=True)
        (target/'creation.json').write_text(json.dumps({'command':cmd,'source':'external-baseline-matrix-v1','kind':kind},indent=2))
    if json.loads((target/'creation.json').read_text())['source']!='external-baseline-matrix-v1':
        raise ValueError('Refuse unrelated existing environment')
    return target


def network_health(*,attempts=1,direct_socks=False):
    if type(attempts) is not int or not 1<=attempts<=3:
        raise ValueError('One to three explicit compute-node health attempts required')
    if type(direct_socks) is not bool:raise ValueError('Explicit boolean direct-SOCKS transport required')
    cmd=['curl','--preproxy','socks5h://127.0.0.1:1080','--proxy','http://127.0.0.1:7897',
         '--head','--fail','--silent','--show-error','--connect-timeout','10','--max-time','25',
         '--output','/dev/null','--write-out','%{http_code}','https://github.com/']
    if direct_socks:cmd=['curl','--proxy','socks5h://127.0.0.1:1080',*cmd[5:]]
    history=[]
    for _ in range(attempts):
        r=subprocess.run(cmd,capture_output=True,text=True)
        history.append({'returncode':r.returncode,'http_status':r.stdout.strip(),'stderr':r.stderr[-500:]})
        if not r.returncode and r.stdout.strip()=='200':
            return {'command':cmd,'http_status':r.stdout.strip(),'compute_node_path_verified':True,
                    'attempt_budget':attempts,'attempts':history,'direct_socks':direct_socks}
    raise RuntimeError('Compute-node proxy path unavailable after bounded health attempts: '+json.dumps(history))


def fetch_deb(a,folder):
    p=Path(folder)/Path(a['filename']).name
    if p.exists():
        if p.stat().st_size!=a['size'] or hashlib.sha256(p.read_bytes()).hexdigest()!=a['sha256']:
            raise ValueError('Existing resource mismatch; do not overwrite')
        return p
    temporary=p.with_name(p.name+'.partial')
    command=['curl','--preproxy','socks5h://127.0.0.1:1080','--proxy','http://127.0.0.1:7897',
             '--location','--fail','--silent','--show-error','--connect-timeout','10','--max-time','120',
             '--continue-at','-','--output',str(temporary),'https://archive.ubuntu.com/ubuntu/'+a['filename']]
    subprocess.run(command,check=True,timeout=130)
    if temporary.stat().st_size!=a['size'] or hashlib.sha256(temporary.read_bytes()).hexdigest()!=a['sha256']:
        raise ValueError('Complete Ubuntu package SHA256 required')
    temporary.replace(p)
    return p
