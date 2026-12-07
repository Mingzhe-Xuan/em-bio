"""Slurm-only task-private binary Python/R runtime installation."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kind',choices=['python','r','buddi','buddi-core'],required=True)
    p.add_argument('--offline-store',type=Path)
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--expected-source',required=True)
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=args.expected_source:
        p.error('External resource installation/compilation requires Slurm and exact source')
    import subprocess,re,shutil
    from concurrent.futures import ThreadPoolExecutor
    from emfm.data.download import sha256_file
    from emfm.infrastructure.external_baselines.resources import apt_records,ensure_venv,network_health,fetch_deb,validate_resource_store
    from emfm.infrastructure.external_baselines.relay import http_relay
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.infrastructure.r_runtime import relocate_r
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'external-baseline-resources',args.run_id,estimated_output_bytes=16*2**20,scratch_bytes=512*2**20)
    environments=args.storage_root/'environments/external-baselines-v1';environments.mkdir(parents=True,exist_ok=True)
    temporary=args.storage_root/'cache/external-baselines/tmp'/os.environ['SLURM_JOB_ID'];temporary.mkdir(parents=True,exist_ok=True)
    os.environ['TMPDIR']=str(temporary)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'kind':args.kind,'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    if args.offline_store:
        offline=validate_resource_store(args.offline_store)
        health={'network_used':False,'mode':'publisher-verified SFTP resource store','manifest_sha256':sha256_file(args.offline_store/'resource-manifest.json')}
    else:health=network_health()
    (output/'network-health.json').write_text(json.dumps(health,indent=2))
    if args.kind in ['python','buddi','buddi-core']:
        target=ensure_venv(environments/args.kind,args.kind)
        packages=['numpy==1.23.5','scipy==1.10.1','pandas==1.5.3','scikit-learn==1.2.2','numba==0.57.1','cvxpy==1.4.4','joblib==1.4.2','altair==4.2.2'] if args.kind=='python' else [
            'tensorflow-cpu==2.13.0','tensorflow-estimator==2.13.0','numpy==1.23.5','scipy==1.10.1','pandas==1.5.3',
            'numba==0.57.1','scikit-learn==1.2.2',
            'scanpy==1.8.2','anndata==0.8.0','matplotlib==3.6.3','seaborn==0.11.2','pydeseq2==0.3.1',
            'numpy-groupies==0.9.22','umap-learn==0.5.2','tqdm==4.62.3','upsetplot==0.8.0','ipywidgets==7.6.5',
            'matplotlib-inline==0.1.6','matplotlib-venn==0.11.6']
        if args.kind=='buddi-core':packages=[
            'tensorflow-cpu==2.13.0','tensorflow-estimator==2.13.0','numpy==1.23.5','scipy==1.10.1','pandas==1.5.3',
            'scikit-learn==1.2.2','matplotlib==3.6.3','seaborn==0.11.2','tqdm==4.62.3','ipywidgets==7.6.5']
        env=os.environ.copy();env.update(UV_CACHE_DIR=str(args.storage_root/'cache/uv-external'),UV_HTTP_TIMEOUT='30',UV_NO_PROGRESS='1',
                                        UV_CONCURRENT_DOWNLOADS='2',UV_CONCURRENT_BUILDS='1',UV_HTTP_RETRIES='1')
        from contextlib import nullcontext
        with (nullcontext(None) if args.offline_store else http_relay()) as proxy:
            if proxy:env.update(ALL_PROXY='socks5h://127.0.0.1:1080',HTTP_PROXY=proxy,HTTPS_PROXY=proxy)
            cmd=['cache/fm-python-bootstrap/uv','--no-config','pip','install','--python',str(target/'bin/python')]
            if args.kind=='python':cmd+=['--only-binary',':all:']
            if args.offline_store:cmd+=['--offline','--no-index','--find-links',str(args.offline_store/'wheels')]
            else:cmd+=['--index-url','https://pypi.org/simple']
            cmd+=packages
            r=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=5400)
            (output/'installation.json').write_text(json.dumps({'command':cmd,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr},indent=2))
            if r.returncode:raise RuntimeError(r.stderr[-3000:])
        for action in ['freeze','check']:
            r=subprocess.run(['cache/fm-python-bootstrap/uv','--no-config','pip',action,'--python',str(target/'bin/python')],capture_output=True,text=True,env=env)
            (output/(action+'.txt')).write_text(r.stdout+r.stderr)
            if r.returncode:raise RuntimeError('External Python '+action+' failed')
        print('EXTERNAL_PYTHON_READY',args.kind,flush=True)
    else:
        target=ensure_venv(environments/'r','r');prefix=target/'runtime'
        debs=(args.offline_store/'r-debs') if args.offline_store else args.storage_root/'cache/external-baselines/r-debs'
        debs.mkdir(parents=True,exist_ok=True)
        requested=['r-base-core','libblas3','liblapack3','r-cran-rcpp','r-cran-rcpparmadillo','r-cran-snowfall','r-cran-glmnet',
                   'r-bioc-singlecellexperiment','r-bioc-scran','r-cran-nmf','r-bioc-biocparallel','r-cran-gplots',
                   'r-cran-foreach','r-cran-doparallel','r-cran-rlist','r-bioc-edger']
        if args.offline_store:packages=json.loads((args.offline_store/'apt-snapshot.json').read_text())
        else:
            cmd=['apt-cache','depends','--recurse','--no-recommends','--no-suggests','--no-conflicts','--no-breaks','--no-replaces','--no-enhances']+requested
            result=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
            names=sorted(set(requested)|{line.strip() for line in result.stdout.splitlines() if re.fullmatch(r'r-(?:cran|bioc)-[a-z0-9+.-]+',line.strip())})
            metadata=subprocess.run(['apt-cache','show','--no-all-versions',*names],capture_output=True,text=True,timeout=120)
            packages=apt_records(metadata.stdout)
        if not set(requested)<={r['package'] for r in packages}:raise ValueError('Every requested R package needs exact vendor metadata')
        (output/'apt-snapshot.json').write_text(json.dumps(packages,indent=2))
        def download(a):
            if args.offline_store and not (debs/Path(a['filename']).name).exists():raise FileNotFoundError('Incomplete offline R payload, no network fallback')
            path=fetch_deb(a,debs);print('R_RESOURCE_READY',a['package'],a['version'],flush=True);return path
        with ThreadPoolExecutor(max_workers=2) as pool:archives=list(pool.map(download,packages))
        if not (target/'r-runtime-ready.json').exists():
            if prefix.exists():raise FileExistsError('Partial R prefix retained; inspect before recovery')
            prefix.mkdir()
            for archive in archives:subprocess.run(['dpkg-deb','-x',str(archive),str(prefix)],check=True)
            runtime=relocate_r(target)
            script=Path(runtime['rscript']);content=script.read_text()
            library=prefix.absolute()/'usr/lib/R/site-library'
            content=content.replace('export R_LIBS_USER=NULL R_LIBS_SITE=NULL','export R_LIBS_USER='+str(library)+' R_LIBS_SITE='+str(library))
            script.write_text(content);script.chmod(0o755)
            (target/'r-runtime-ready.json').write_text(json.dumps({**runtime,'site_library':str(library),'vendor_packages':packages},indent=2))
        command=[str((target/'bin/Rscript').absolute()),'--vanilla','-e',
            "for(p in c('Rcpp','RcppArmadillo','snowfall','glmnet','SingleCellExperiment','scran','NMF','BiocParallel','gplots','edgeR','rlist','doParallel')){library(p,character.only=TRUE);cat(p,as.character(packageVersion(p)),'\\n')};print(sessionInfo())"]
        smoke=subprocess.run(command,capture_output=True,text=True,timeout=180)
        (output/'r-namespace-smoke.txt').write_text(smoke.stdout+smoke.stderr)
        if smoke.returncode:raise RuntimeError(smoke.stderr[-3000:])
        print('EXTERNAL_R_READY',flush=True)
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps({'complete':True,'output':str(output)}),flush=True)


if __name__=='__main__':main()
