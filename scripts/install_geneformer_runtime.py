"""Create an isolated GF runtime using immutable, hardlinked existing GPU wheels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import zipfile


def target_paths(root, target=None):
    root=Path(root).resolve();target=Path(target) if target is not None else root/'.venv-gf'
    if target.resolve()!=root/'.venv-gf' or target.is_symlink():
        raise ValueError('GF installation target must be the dedicated nonsymlink task .venv-gf')
    return root/'.venv-fm',target


def validate_bootstrap(record, root, version):
    _,target=target_paths(root)
    if Path(record['venv']).resolve()!=target or record['python']!=version:
        raise ValueError('Exact task GF bootstrap interpreter record required')


def install_commands(root, index_url):
    root=Path(root).resolve();_,target=target_paths(root)
    uv=root/'cache/fm-python-bootstrap/uv';python=target/'bin/python'
    wheel=json.loads((root/'configs/torch-cu128-wheel.json').read_text())
    base=[str(uv),'--no-config','pip','install','--python',str(python),'--link-mode','hardlink',
          '--constraint',str(root/'configs/constraints-fm.txt'),'--index-url',index_url]
    return [base+[str(root/'cache/fm-wheels'/wheel['filename'])],
            base+['--requirement',str(root/'configs/requirements-geneformer-runtime.txt')]]


def execute_installs(commands, environment, runner=None):
    runner=subprocess.run if runner is None else runner
    for command in commands:runner(command,env=environment,check=True,timeout=2400)


def network_environment(root, mode):
    if mode not in ('direct','loopback-socks'):
        raise ValueError('Explicit direct or loopback-socks route required')
    environment=dict(os.environ)
    for key in ('ALL_PROXY','HTTP_PROXY','HTTPS_PROXY','all_proxy','http_proxy','https_proxy','NO_PROXY','no_proxy'):
        environment.pop(key,None)
    environment.update(UV_CACHE_DIR=str(Path(root)/'cache/uv'),UV_NO_PROGRESS='1',UV_HTTP_TIMEOUT='60',UV_HTTP_RETRIES='1')
    if mode=='loopback-socks':
        environment.update(ALL_PROXY='socks5h://127.0.0.1:1080',HTTP_PROXY='socks5h://127.0.0.1:1080',HTTPS_PROXY='socks5h://127.0.0.1:1080')
    else:
        environment['NO_PROXY']='*'
    return environment


def health_commands(index_url, mode):
    route=['--proxy','socks5h://127.0.0.1:1080','--noproxy',''] if mode=='loopback-socks' else ['--noproxy','*']
    base=['curl','--disable',*route,'--fail','--silent','--show-error','--connect-timeout','10',
          '--max-time','25','--output',os.devnull]
    commands=[]
    if mode=='loopback-socks':commands.append(base+['--head','https://github.com/'])
    commands.append(base+['--location','--max-filesize','1048576',index_url.rstrip('/')+'/transformers/'])
    return commands


def base_fingerprint(root):
    base=Path(root)/'.venv-fm';python=base/'bin/python'
    freeze=subprocess.check_output([str(python),'-m','pip','freeze'],text=True)
    paths=['torch/__init__.py','transformers/__init__.py','transformers/models/bert/modeling_bert.py',
           'tokenizers/__init__.py','numpy/__init__.py','pandas/__init__.py']
    site=base/'lib/python3.12/site-packages'
    files={name:hashlib.sha256((site/name).read_bytes()).hexdigest() for name in paths}
    return {'freeze_sha256':hashlib.sha256(freeze.encode()).hexdigest(),'critical_code_sha256':files}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap-record',type=Path)
    parser.add_argument('--network-mode',choices=('direct','loopback-socks'),default='loopback-socks')
    parser.add_argument('--index-url',choices=('https://pypi.org/simple/','https://mirrors.ustc.edu.cn/pypi/simple/'),
                        default='https://mirrors.ustc.edu.cn/pypi/simple/')
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Runtime installation requires Slurm')
    from emfm.data.download import sha256_file
    root=Path.cwd().resolve();base,target=target_paths(root);job=os.environ['SLURM_JOB_ID']
    if args.bootstrap_record is None and target.exists():
        raise FileExistsError('Existing GF environment requires an exact bootstrap resume record')
    started=time.perf_counter();before=base_fingerprint(root)
    Path(f'logs/gf-base-fingerprint-before-{job}.json').write_text(json.dumps(before,indent=2))
    uvconfig=json.loads(Path('configs/uv-bootstrap.json').read_text())
    uvwheel=root/'cache/fm-python-bootstrap'/uvconfig['filename'];uv=root/'cache/fm-python-bootstrap/uv'
    if uvwheel.stat().st_size!=uvconfig['size'] or sha256_file(uvwheel)!=uvconfig['sha256']:
        raise ValueError('Existing uv wheel must retain its full publisher checksum')
    with zipfile.ZipFile(uvwheel) as archive:
        names=[n for n in archive.namelist() if Path(n).name=='uv'];assert len(names)==1
        if uv.read_bytes()!=archive.read(names[0]):raise ValueError('Task uv executable differs from verified wheel')
    torchconfig=json.loads(Path('configs/torch-cu128-wheel.json').read_text())
    torchwheel=root/'cache/fm-wheels'/torchconfig['filename']
    if torchwheel.stat().st_size!=torchconfig['size'] or sha256_file(torchwheel)!=torchconfig['sha256']:
        raise ValueError('Existing CUDA Torch wheel must retain its full publisher checksum')
    if (root/'cache/uv').stat().st_dev!=root.stat().st_dev:
        raise ValueError('Shared immutable wheel cache and isolated venv must permit hardlinks')
    plan=json.loads(Path('logs/sciplex3-s1030-expansion-v1-submission.json').read_text());pending=0
    for key,r in plan['jobs'].items():
        if key.startswith('eval_') or '_fixedcal' in key:continue
        status=Path('logs/job-'+r['job_id']+'-status.json')
        if not status.exists() or json.loads(status.read_text())['exit_code']!=0:pending+=1
    assets=json.loads(Path('configs/geneformer-v2-316m-assets.json').read_text())['assets'];remaining=0
    for a in assets:
        sizes=[p.stat().st_size for p in (root/'models/geneformer-v2-316m'/a['filename'],
                 root/'models/geneformer-v2-316m'/(a['filename']+'.partial')) if p.exists()]
        remaining+=max(0,a['size']-max(sizes,default=0))
    required=(8+pending*.6+1.5)*2**30+remaining
    if shutil.disk_usage(root).free<=required:raise ValueError('Insufficient disk after full pending-output/environment reserves')
    environment=network_environment(root,args.network_mode)
    for command in health_commands(args.index_url,args.network_mode):
        subprocess.run(command,env=environment,check=True,timeout=30)
    python=target/'bin/python'
    if args.bootstrap_record is None:
        interpreter=Path(subprocess.check_output([str(base/'bin/python'),'-c','import sys; print(sys._base_executable)'],text=True).strip()).resolve()
        if not interpreter.is_relative_to(root/'cache/python'):raise ValueError('Managed task Python required')
        subprocess.run([str(interpreter),'-m','venv',str(target)],check=True)
        version=subprocess.check_output([str(python),'--version'],text=True).strip()
        bootstrap={'job_id':job,'venv':str(target),'python':version,'interpreter':str(interpreter),'scope':'Isolated runtime bootstrap only'}
        bootstrap_path=Path(f'logs/gf-python-bootstrap-{job}.json');bootstrap_path.write_text(json.dumps(bootstrap,indent=2))
    else:
        if not args.bootstrap_record.resolve().is_relative_to(root/'logs'):raise ValueError('Task log bootstrap record required')
        version=subprocess.check_output([str(python),'--version'],text=True).strip()
        bootstrap_path=args.bootstrap_record;validate_bootstrap(json.loads(bootstrap_path.read_text()),root,version)
    try:
        execute_installs(install_commands(root,args.index_url),environment)
        subprocess.run([str(python),'-m','pip','check'],env=environment,check=True)
        freeze=subprocess.check_output([str(python),'-m','pip','freeze'],env=environment,text=True)
        Path(f'logs/gf-runtime-freeze-{job}.txt').write_text(freeze)
        packages=['torch','transformers','tokenizers','numpy','scipy','pandas','scanpy','datasets','peft','bitsandbytes']
        code="import json; from importlib.metadata import version; print(json.dumps({p:version(p) for p in "+repr(packages)+"}))"
        versions=json.loads(subprocess.check_output([str(python),'-c',code],env=environment,text=True))
        if versions['torch']!='2.7.1+cu128' or versions['transformers']!='4.46.0':raise ValueError('Pinned GF runtime versions required')
    finally:
        after=base_fingerprint(root);Path(f'logs/gf-base-fingerprint-after-{job}.json').write_text(json.dumps(after,indent=2))
        if after!=before:raise RuntimeError('Existing State freeze or selected core files changed during isolated GF installation')
    record={'job_id':job,'commit':os.environ.get('EMFM_JOB_SOURCE_COMMIT'),'venv':str(target),'python':version,
            'bootstrap_record':str(bootstrap_path),'packages':versions,'base_fingerprint_verified_unchanged':True,
            'base_fingerprint_scope':'Full installed distribution freeze plus six selected core code files; no claim of whole-tree hashing',
            'requirements_sha256':sha256_file('configs/requirements-geneformer-runtime.txt'),
            'index_url':args.index_url,'network_mode':args.network_mode,'link_mode':'hardlink','seconds':time.perf_counter()-started,
            'scope':'Dependency runtime only; native GF source/model/GPU outputs not yet verified'}
    Path(f'logs/gf-runtime-{job}.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)


if __name__=='__main__':main()
