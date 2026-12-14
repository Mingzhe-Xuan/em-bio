"""One unchanged native external method on an entire frozen fold, in Slurm."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','item','source-cache','archive-cache','rscript','output']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['method','expected-source']:p.add_argument('--'+name,required=True)
    p.add_argument('--epic-maxit',type=int)
    p.add_argument('--mode',choices=['cold','warm'],required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Real method efficiency requires Slurm and exact submitted source')
    from emfm.evaluation.external_baselines.providers import Provider
    from emfm.evaluation.efficiency.statistical import run_provider
    if not a.output.is_dir() or a.output.is_symlink():raise ValueError('New owned controller-created output directory required')
    item=json.loads(a.item.read_text())
    if Path(item['directory']).name!=item['directory'] or item['directory'] in ['.','..']:raise ValueError('Literal original fold directory required')
    run_provider(a.input,item,a.method,lambda name:Provider('blade' if name=='blade-source-panel-rna' else name,a.source_cache,a.archive_cache,a.rscript,epic_maxit=a.epic_maxit),
        mode=a.mode,output=a.output)


if __name__=='__main__':main()
