"""Install unchanged pinned BayesPrism into the task-private R library in Slurm."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['rscript','source-cache','storage-root']:p.add_argument('--'+key,type=Path,required=True)
    for key in ['run-id','expected-source']:p.add_argument('--'+key,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:p.error('Author compilation requires Slurm and exact source')
    import subprocess
    from emfm.evaluation.external_baselines.io import author_source
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.data.download import sha256_file
    root,source=author_source('bayesprism',a.source_cache)
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'external-baseline-resources',a.run_id,estimated_output_bytes=16*2**20,scratch_bytes=512*2**20)
    env=os.environ.copy();temporary=a.storage_root/'cache/external-baselines/tmp'/os.environ['SLURM_JOB_ID'];temporary.mkdir(parents=True,exist_ok=True);env['TMPDIR']=str(temporary)
    code='library <- .libPaths()[1];stopifnot(grepl("external-baselines-v1/r/runtime",library,fixed=TRUE));install.packages(commandArgs(TRUE)[1],repos=NULL,type="source",lib=library);library(BayesPrism);stopifnot(as.character(packageVersion("BayesPrism"))=="2.2.3");writeLines(normalizePath(commandArgs(TRUE)[1]),file.path(find.package("BayesPrism"),"external-author-source.txt"));print(sessionInfo())'
    command=[str(a.rscript),'--vanilla','-e',code,str(root/'BayesPrism')]
    r=subprocess.run(command,capture_output=True,text=True,env=env,timeout=1800)
    (output/'installation.json').write_text(json.dumps({'command':command,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr},indent=2))
    if r.returncode:raise RuntimeError(r.stderr[-3000:])
    (output/'completed.json').write_text(json.dumps({'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'complete':True,'author':source,'storage':storage,'artifacts':{'installation.json':{'size':(output/'installation.json').stat().st_size,'sha256':sha256_file(output/'installation.json')}}},indent=2))


if __name__=='__main__':main()
