"""Install the exact publisher Geneformer source in the isolated GF environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import time
import zipfile


def verified_members(archive, manifest):
    archive=Path(archive)
    if archive.stat().st_size!=manifest['archive_size'] or hashlib.sha256(archive.read_bytes()).hexdigest()!=manifest['archive_sha256']:
        raise ValueError('Exact native archive size and checksum required')
    prefix=manifest['archive_prefix']+'/'
    expected={prefix+r['path']:r for r in manifest['assets']}
    if len(expected)!=len(manifest['assets']):raise ValueError('Unique source assets required')
    output={}
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist())!=sorted(expected):raise ValueError('Exact unique native source members required')
        for info in z.infolist():
            path=PurePosixPath(info.filename)
            if path.is_absolute() or '..' in path.parts or '\\' in info.filename or stat.S_ISLNK(info.external_attr>>16):
                raise ValueError('Only safe regular publisher members are allowed')
            data=z.read(info);r=expected[info.filename]
            if len(data)!=r['size'] or hashlib.sha256(data).hexdigest()!=r['sha256']:
                raise ValueError('Publisher source member checksum failed')
            output[r['path']]=data
    return output


def install_command(root, source):
    root=Path(root).resolve();source=Path(source).resolve()
    if not source.is_relative_to(root/'cache/foundation-source'):
        raise ValueError('Installation source must be the verified task source cache')
    return [str(root/'.venv-gf/bin/python'),'-m','pip','install','--no-index','--no-deps',
            '--no-build-isolation',str(source)]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Native package installation requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    from install_geneformer_runtime import base_fingerprint,target_paths
    from emfm.data.download import sha256_file
    root=Path.cwd().resolve();_,target=target_paths(root);python=target/'bin/python'
    before=base_fingerprint(root);started=time.perf_counter()
    runtime=json.loads((root/'logs/gf-runtime-3025.json').read_text())
    status=json.loads((root/'logs/job-3025-status.json').read_text())
    if status['exit_code']!=0 or runtime['commit']!=status['source_commit'] or not runtime['base_fingerprint_verified_unchanged']:
        raise ValueError('Successful isolated runtime provenance required')
    spec_path=root/'configs/geneformer-native-source.json';spec=json.loads(spec_path.read_text())
    archive=root/'cache/foundation-source-archives'/spec['archive_filename']
    members=verified_members(archive,spec)
    source=root/'cache/foundation-source'/spec['archive_prefix']
    if source.is_symlink():raise ValueError('Source cache must not be a symlink')
    for name,data in members.items():
        destination=source/name
        if not destination.resolve().is_relative_to(source.resolve()):raise ValueError('Source cache escaped through symlink')
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():
            if destination.read_bytes()!=data:raise ValueError('Existing publisher source changed')
        else:destination.write_bytes(data)
    output=root/'runs/gf-native-install'/args.run_id;output.mkdir(parents=True,exist_ok=False)
    command=install_command(root,source)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'source_manifest_sha256':sha256_file(spec_path),'command':command,'revision':spec['revision']}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    environment=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PIP_NO_INDEX='1')
    subprocess.run(command,env=environment,check=True,timeout=180)
    check=r'''import hashlib,importlib.metadata,json
from pathlib import Path
import geneformer
spec=json.loads(Path('configs/geneformer-native-source.json').read_text())
base=Path(geneformer.__file__).parent
checks={}
for r in spec['assets']:
 if not r['path'].startswith('geneformer/'):continue
 p=base/r['path'].split('/',1)[1]
 assert p.stat().st_size==r['size'] and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],str(p)
 checks[r['path']]=r['sha256']
assert geneformer.TranscriptomeTokenizer and geneformer.EmbExtractor
print(json.dumps({'package_version':importlib.metadata.version('geneformer'),'installed_files':checks,
 'transformers':importlib.metadata.version('transformers'),'torch':importlib.metadata.version('torch')}))
'''
    result=subprocess.run([str(python),'-c',check],env=environment,check=True,capture_output=True,text=True,timeout=120)
    (output/'native-import.txt').write_text(result.stdout+result.stderr)
    verification=json.loads(result.stdout.strip().splitlines()[-1])
    freeze=subprocess.check_output([str(python),'-m','pip','freeze'],text=True)
    (output/'pip-freeze.txt').write_text(freeze)
    if base_fingerprint(root)!=before:raise RuntimeError('State environment changed during isolated installation')
    done={**config,'config_sha256':sha256_file(output/'config.json'),'verification':verification,
          'base_fingerprint_verified_unchanged':True,'seconds':time.perf_counter()-started,
          'scope':'Exact native package import only; no model inference or scientific comparison yet'}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
