"""After a predeclared formal job succeeds, pin it and run read-only aggregation."""
import argparse,json,os,re,subprocess,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['request','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['request-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual dependent checksums and aggregation require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.efficiency.terminal import resolve_formal
    from emfm.infrastructure.persistent_workspace import validated_persistent_root
    root=validated_persistent_root(Path.cwd(),a.storage_root)
    if (a.request.is_symlink() or not a.request.resolve().is_relative_to(root/'cache/efficiency-v1')
            or sha256_file(a.request)!=a.request_sha256 or not re.fullmatch(r'[A-Za-z0-9_-]+',a.run_id)):
        raise ValueError('Exact owned frozen continuation request and safe output ID required')
    request=json.loads(a.request.read_text())
    if set(request)!=set(['formal','input']):raise ValueError('One predeclared formal and original input parent required')
    formal=request['formal'];folder,status=Path(formal['directory']),Path(formal['status'])
    if (not folder.resolve().is_relative_to(root/'runs/deconvolution-efficiency')
            or not status.resolve().is_relative_to(Path.cwd()/'logs')):
        raise ValueError('Only owned original formal paths allowed')
    layout={'formal':resolve_formal(formal),'input':request['input']}
    destination=root/'cache/efficiency-v1/terminal-layouts';destination.mkdir(parents=True,exist_ok=True)
    path=destination/(a.run_id+'.json');payload=json.dumps(layout,indent=2)
    if path.exists():
        if path.is_symlink() or path.read_text()!=payload:raise ValueError('Previously resolved terminal layout cannot change')
    else:
        with path.open('x') as stream:stream.write(payload)
    code=Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable,str(code/'scripts/efficiency/summarize.py'),'--layout',str(path),
        '--layout-sha256',sha256_file(path),'--storage-root',str(root),'--expected-source',a.expected_source,
        '--run-id',a.run_id,'--plots'],check=True)


if __name__=='__main__':main()
