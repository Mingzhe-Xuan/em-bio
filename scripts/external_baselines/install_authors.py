"""Install unchanged pinned authors into the task-private R library in Slurm."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['rscript','source-cache','storage-root']:p.add_argument('--'+key,type=Path,required=True)
    for key in ['run-id','expected-source']:p.add_argument('--'+key,required=True)
    p.add_argument('--group',choices=['bayesprism','weighted','blend','all'],default='bayesprism')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:p.error('Author compilation requires Slurm and exact source')
    import subprocess
    from emfm.evaluation.external_baselines.io import author_source
    from emfm.infrastructure.external_baselines.authors import installation_plan
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.data.download import sha256_file
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'external-baseline-resources',a.run_id,estimated_output_bytes=16*2**20,scratch_bytes=512*2**20)
    env=os.environ.copy();temporary=a.storage_root/'cache/external-baselines/tmp'/os.environ['SLURM_JOB_ID'];temporary.mkdir(parents=True,exist_ok=True);env['TMPDIR']=str(temporary)
    code=r'''
library_path <- .libPaths()[1]
stopifnot(grepl("external-baselines-v1/r/runtime",library_path,fixed=TRUE))
source <- normalizePath(commandArgs(TRUE)[1])
description <- read.dcf(file.path(source,"DESCRIPTION"))
package <- description[1,"Package"];version <- description[1,"Version"]
installed <- file.path(library_path,package)
marker <- file.path(installed,"external-author-source.txt")
if(dir.exists(installed)){
  stopifnot(file.exists(marker),identical(trimws(readLines(marker)),source))
}else{
  install.packages(source,repos=NULL,type="source",lib=library_path)
}
stopifnot(requireNamespace(package,quietly=TRUE),
          packageVersion(package)==package_version(version),
          normalizePath(find.package(package))==normalizePath(installed))
writeLines(source,marker)
if(package=="ashr")stopifnot(is.function(ashr::mixSQP))
cat(package,version,"PINNED_AUTHOR_READY\n")
print(sessionInfo())
'''
    records=[]
    for name in installation_plan(a.group):
        root,source=author_source(name,a.source_cache)
        command=[str(a.rscript),'--vanilla','-e',code,str(root/'BayesPrism' if name=='bayesprism' else root)]
        r=subprocess.run(command,capture_output=True,text=True,env=env,timeout=3600)
        records.append({'name':name,'author':source,'command':command,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        (output/'installation.json').write_text(json.dumps(records,indent=2))
        if r.returncode:raise RuntimeError(name+' pinned installation failed: '+r.stderr[-4000:])
        print('PINNED_AUTHOR_READY',name,flush=True)
    (output/'completed.json').write_text(json.dumps({'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'complete':True,'group':a.group,'storage':storage,'artifacts':{'installation.json':{'size':(output/'installation.json').stat().st_size,'sha256':sha256_file(output/'installation.json')}}},indent=2))


if __name__=='__main__':main()
