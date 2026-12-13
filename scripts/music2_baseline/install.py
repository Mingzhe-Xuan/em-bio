"""Compile the isolated pinned nnls dependency in Slurm, never on login."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['package','rscript','library','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Slurm snapshot required')
    plan=json.loads((Path(__file__).resolve().parents[2]/'configs/music2-baseline-v1.json').read_text())
    if hashlib.sha256(a.package.read_bytes()).hexdigest()!=plan['nnls']['sha256']:raise ValueError('Pinned nnls source required')
    a.output.mkdir(parents=True,exist_ok=False);a.library.mkdir(parents=True,exist_ok=True)
    if (a.library/'nnls').exists():raise ValueError('Do not overwrite another installation; use a fresh task library')
    env={**os.environ,'R_LIBS_USER':str(a.library)}
    code='.libPaths(c(commandArgs(TRUE)[2],.libPaths()));install.packages(commandArgs(TRUE)[1],repos=NULL,type="source",lib=commandArgs(TRUE)[2]);stopifnot(requireNamespace("nnls",quietly=TRUE),as.character(packageVersion("nnls"))=="1.6",normalizePath(find.package("nnls"))==normalizePath(file.path(commandArgs(TRUE)[2],"nnls")));print(sessionInfo())'
    r=subprocess.run([str(a.rscript),'--vanilla','-e',code,str(a.package),str(a.library)],capture_output=True,text=True,env=env,timeout=900)
    (a.output/'installation.stdout').write_text(r.stdout);(a.output/'installation.stderr').write_text(r.stderr)
    if r.returncode:raise RuntimeError('nnls installation failed; complete diagnostics saved')
    records={q.name:{'size':q.stat().st_size,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()} for q in a.output.iterdir() if q.is_file()}
    (a.output/'completed.json').write_text(json.dumps({'complete':True,'job_id':os.environ['SLURM_JOB_ID'],
        'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'nnls':plan['nnls'],'artifacts':records},indent=2))

if __name__=='__main__':main()
