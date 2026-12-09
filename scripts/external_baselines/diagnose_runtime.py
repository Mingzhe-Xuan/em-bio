"""Allocated-node diagnostic only; no biological data or model fitting."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=['cuda','blade','blade-parallel'],required=True);p.add_argument('--expected-source',required=True);p.add_argument('--run-id',required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:p.error('Runtime diagnostic requires Slurm and exact source')
    import subprocess
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    output,storage=persistent_task_output(Path.cwd(),Path('/data/users/xmz/em-bio'),'external-baseline-resources',a.run_id,estimated_output_bytes=2**20,scratch_bytes=64*2**20)
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'kind':a.kind,'storage':storage}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    if a.kind=='cuda':
        import ctypes
        result={k:os.environ.get(k) for k in ['LD_LIBRARY_PATH','LD_PRELOAD','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','CUDA_HOME']}
        for label,cmd in [('smi',['nvidia-smi']),('cuda_links',['bash','-c','for p in /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/local/cuda/compat/libcuda.so*; do test ! -e "$p" || readlink -f "$p"; done']),('kernel_driver',['cat','/proc/driver/nvidia/version'])]:
            r=subprocess.run(cmd,capture_output=True,text=True);result[label]={'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
        cuda=ctypes.CDLL('libcuda.so.1');v=ctypes.c_int();result['cuDriverGetVersion']=cuda.cuDriverGetVersion(ctypes.byref(v));result['cuda_driver_api_version']=v.value;result['cuInit']=cuda.cuInit(0)
        result['loaded_libcuda_maps']=[line for line in Path('/proc/self/maps').read_text().splitlines() if 'libcuda' in line]
        import torch
        result.update(torch=torch.__version__,torch_cuda=torch.version.cuda,cuda_available=torch.cuda.is_available(),gpu_count=torch.cuda.device_count())
    elif a.kind=='blade':
        import sys,importlib,numpy as np
        from emfm.evaluation.external_baselines.io import author_source
        root,source=author_source('blade',Path('/data/users/xmz/em-bio/cache/external-baselines/author-sources'))
        sys.path.insert(0,str(root));module=importlib.import_module('Deconvolution.BLADE')
        result={'author':source,'ExpF':module.ExpF(np.array([[1.,3.],[2.,2.]]),2).tolist()}
        np.testing.assert_allclose(result['ExpF'],[[.25,.75],[.5,.5]])
        x=np.log1p(np.array([[8,1],[1,8],[3,4],[4,3]],float));y=np.array([[6.,3.],[3,6],[4,3],[3,4]])
        initial,_=module.SVR_Initialization(x,y,Njob=1,Nus=[.25,.5,.75]);result['native_SVR_initialization']=np.asarray(initial).tolist()
    else:
        import sys,importlib
        from emfm.evaluation.external_baselines.io import author_source
        from emfm.infrastructure.external_baselines.blade_parallel import probe
        if int(os.environ.get('SLURM_CPUS_PER_TASK','0'))!=2:raise ValueError('Explicit two-worker software-probe allocation required')
        root,source=author_source('blade',Path('/data/users/xmz/em-bio/cache/external-baselines/author-sources'))
        sys.path.insert(0,str(root));module=importlib.import_module('Deconvolution.BLADE')
        result={'author':source,**probe(module.ExpF,workers=2)}
    (output/'diagnosis.json').write_text(json.dumps(result,indent=2))
    completed={**record,'complete':True}
    if a.kind=='blade-parallel':
        from emfm.data.download import sha256_file
        completed['artifacts']={name:{'size':(output/name).stat().st_size,'sha256':sha256_file(output/name)}
                                for name in ['config.json','diagnosis.json']}
        completed['diagnostic_completed_not_baseline_recovered']=True
    (output/'completed.json').write_text(json.dumps(completed,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
