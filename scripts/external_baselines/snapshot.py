"""Run one published immutable Git export while queued jobs use newer main."""
import argparse,hashlib,json,os,subprocess,tarfile,tempfile
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True);p.add_argument('--environment',required=True)
    p.add_argument('--cuda-runtime',type=Path)
    p.add_argument('script');p.add_argument('arguments',nargs=argparse.REMAINDER);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Scientific source export execution requires Slurm')
    repo=Path('/home/xmz/projects/em-bio');subprocess.run(['git','cat-file','-e',a.source+'^{commit}'],cwd=repo,check=True)
    if len(a.source)!=40 or any(c not in '0123456789abcdef' for c in a.source):raise ValueError('Exact full published commit required')
    relative=Path(a.script)
    if relative.is_absolute() or '..' in relative.parts or not str(relative).startswith('scripts/'):raise ValueError('Tracked task script required')
    root=Path('/data/users/xmz/em-bio/cache/external-source-snapshots')
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=a.source[:12]+'-'+os.environ['SLURM_JOB_ID']+'-',dir=root) as folder:
        folder=Path(folder);archive=folder/'source.tar'
        with archive.open('wb') as stream:subprocess.run(['git','archive','--format=tar',a.source],cwd=repo,stdout=stream,check=True)
        code=folder/'source';code.mkdir()
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                if member.issym() or member.islnk() or not (code/member.name).resolve().is_relative_to(code.resolve()):raise ValueError('Safe regular source export required')
            tar.extractall(code)
        env=os.environ.copy();env.update(PYTHONPATH=str(code/'src'),EMFM_JOB_SOURCE_COMMIT=a.source,EMFM_SOURCE_DIRECTORY=str(code))
        if a.cuda_runtime:
            import sys
            sys.path.insert(0,str(code/'src'))
            from emfm.infrastructure.external_baselines.driver import private_driver_environment
            env=private_driver_environment(env,a.cuda_runtime,Path('/proc/driver/nvidia/version').read_text())
        for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[name]='1'
        for name in ['ALL_PROXY','HTTP_PROXY','HTTPS_PROXY','all_proxy','http_proxy','https_proxy']:env.pop(name,None)
        proof={'source_commit':a.source,'job_id':os.environ['SLURM_JOB_ID'],'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'script':a.script,'environment':a.environment}
        (repo/'logs'/('external-source-export-'+os.environ['SLURM_JOB_ID']+'.json')).write_text(json.dumps(proof,indent=2))
        r=subprocess.run([a.environment,str(code/a.script),*a.arguments],cwd=repo,env=env)
        raise SystemExit(r.returncode)


if __name__=='__main__':main()
