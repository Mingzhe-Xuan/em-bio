"""Fresh native worker after controller provenance checks, matching DSSC worker."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','author','rscript','r-library','output','preflight']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--case',required=True);p.add_argument('--method',choices=['music','music2-t'],required=True)
    p.add_argument('--mode',choices=['cold','warm'],required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('SLURM_CPUS_PER_TASK','0'))!=12:p.error('Matched immutable Slurm required')
    from emfm.evaluation.music2_baseline.study import digest
    proof=json.loads(a.preflight.read_text())
    if (proof['job_id']!=os.environ['SLURM_JOB_ID'] or proof['source_commit']!=os.environ['EMFM_JOB_SOURCE_COMMIT']
            or proof['input_manifest_sha256']!=digest(a.input/'completed.json')):raise ValueError('Same-controller complete provenance preflight required')
    from emfm.evaluation.efficiency.statistical import run_provider
    from emfm.evaluation.music_major.provider import Provider
    index=json.loads((a.input/'folds.json').read_text());item=next(r for r in index if r['directory']==a.case)
    a.output.mkdir(parents=True,exist_ok=False)
    factory=lambda method:Provider(method,author=a.author,rscript=a.rscript,r_library=a.r_library,output=a.output/'calls')
    run_provider(a.input,item,a.method,factory,mode=a.mode,output=a.output)


if __name__=='__main__':main()
