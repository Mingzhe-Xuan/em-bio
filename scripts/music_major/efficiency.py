"""Matched 12-CPU/48-GiB cold and warm workloads; every call is a fresh fit."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','author','rscript','r-library','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--method',choices=['music','music2-t'],required=True)
    p.add_argument('--dataset',choices=['kang','baron','cellbench','gse220605'],required=True)
    p.add_argument('--mode',choices=['cold','warm'],required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('SLURM_CPUS_PER_TASK','0'))!=12:p.error('Matched12CPU Slurm required')
    from emfm.evaluation.music2_baseline.study import digest,seal,write
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.efficiency.statistical import run_provider
    from emfm.evaluation.music_major.provider import Provider
    plan=json.loads(Path('configs/deconvolution-state-mixture-v1.json').read_text())['parents']['input-bundle']
    index,_=validated_bundle(a.input,Path('logs/job-'+plan['job_id']+'-status.json'),plan['source'],plan['manifest_sha256'])
    item=next(r for r in index if r['dataset']==a.dataset);a.output.mkdir(parents=True,exist_ok=False)
    factory=lambda method:Provider(method,author=a.author,rscript=a.rscript,r_library=a.r_library,output=a.output/'calls')
    result=run_provider(a.input,item,a.method,factory,mode=a.mode,output=a.output)
    seal(a.output,{'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
        'kind':'efficiency','dataset':a.dataset,'method':a.method,'mode':a.mode,
        'protocol_sha256':digest('configs/music-major-v1.json'),'cpus':12,'memory_GiB':48,'BLAS_threads':1})
    print('EFFICIENCY_COMPLETE',a.method,a.dataset,a.mode,flush=True)


if __name__=='__main__':main()
