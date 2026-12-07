"""Extract and test matching native userspace inside a new task-private venv."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,required=True);p.add_argument('--storage-root',type=Path,required=True)
    p.add_argument('--expected-source',required=True);p.add_argument('--run-id',required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:p.error('Native driver extraction/test requires Slurm and exact source')
    import subprocess,re
    from emfm.data.download import sha256_file
    from emfm.infrastructure.external_baselines.resources import ensure_venv
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    spec=json.loads((Path(__file__).resolve().parents[2]/'configs/external-cuda-native-runtime-v1.json').read_text())
    kernel=Path('/proc/driver/nvidia/version').read_text()
    if not re.search(r'\s'+re.escape(spec['kernel_driver'])+r'\s',kernel):raise ValueError('Private native package must match actually loaded kernel')
    if a.package.stat().st_size!=spec['size'] or sha256_file(a.package)!=spec['sha256']:raise ValueError('Exact official native package SHA required')
    for field,wanted in [('Package',spec['package']),('Version',spec['package_version']),('Architecture','amd64')]:
        value=subprocess.check_output(['dpkg-deb','--field',str(a.package),field],text=True).strip()
        if value!=wanted:raise ValueError('Exact official native package identity required')
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'external-baseline-resources',a.run_id,estimated_output_bytes=2**20,scratch_bytes=512*2**20)
    target=ensure_venv(a.storage_root/'environments/external-baselines-v1/cuda-native-580.178.04','cuda-native-580.178.04')
    prefix=target/'runtime';extracted=target/'native-driver-extracted.json'
    if not extracted.exists():
        if prefix.exists():raise FileExistsError('Unverified private extraction retained; inspect before retry')
        prefix.mkdir();subprocess.run(['dpkg-deb','--extract',str(a.package),str(prefix)],check=True)
        for path in prefix.rglob('*'):
            if path.is_symlink() and os.path.isabs(os.readlink(path)):
                destination=prefix/os.readlink(path).lstrip('/')
                if not destination.exists():raise ValueError('Private package symlink destination required')
                path.unlink();path.symlink_to(os.path.relpath(destination,path.parent))
        extracted.write_text(json.dumps({'package_sha256':spec['sha256'],'kernel_driver':spec['kernel_driver']},indent=2))
    if json.loads(extracted.read_text())['package_sha256']!=spec['sha256']:raise ValueError('Existing private extraction mismatch')
    library=prefix/'usr/lib/x86_64-linux-gnu'
    for name in ['libcuda.so.1','libnvidia-ml.so.1']:
        if not (library/name).resolve().is_relative_to(target.resolve()) or spec['kernel_driver'] not in (library/name).resolve().name:raise ValueError('Matching native library symlinks required')
    env=os.environ.copy();env['LD_LIBRARY_PATH']=str(library)+((':'+env['LD_LIBRARY_PATH']) if env.get('LD_LIBRARY_PATH') else '')
    code="import ctypes,json,torch;from pathlib import Path;from emfm.infrastructure.external_baselines.driver import native_cuda_maps;c=ctypes.CDLL('libcuda.so.1');status=c.cuInit(0);assert status==0,status;assert torch.cuda.is_available() and torch.cuda.device_count()==1;x=torch.ones((128,128),device='cuda');y=x@x;torch.cuda.synchronize();assert float(y.sum())==2097152.;print(json.dumps({'cuda_matrix_test_passed':True,'gpu':torch.cuda.get_device_name(0),'capability':torch.cuda.get_device_capability(0),'libcuda_maps':native_cuda_maps(Path('/proc/self/maps').read_text())}))"
    r=subprocess.run(['/home/xmz/projects/em-bio/.venv-fm/bin/python','-c',code],capture_output=True,text=True,env=env,timeout=180)
    (output/'validation.json').write_text(json.dumps({'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr},indent=2))
    if r.returncode:raise RuntimeError('Matching private native validation failed: '+r.stderr[-2000:])
    result=json.loads(r.stdout.strip().splitlines()[-1])
    if not result['libcuda_maps'] or not all(str(library) in line for line in result['libcuda_maps']):raise ValueError('Actual CUDA library must come from private matching package')
    record={'kernel_driver':spec['kernel_driver'],'package_sha256':spec['sha256'],**result,'libraries':{
        q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in library.iterdir() if q.is_file()}}
    (target/'native-driver-ready.json').write_text(json.dumps(record,indent=2))
    (output/'completed.json').write_text(json.dumps({'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'complete':True,'storage':storage,'target':str(target),'validation':record},indent=2))
    print(json.dumps({'complete':True,'kernel':spec['kernel_driver'],'private_native_validated':True}),flush=True)


if __name__=='__main__':main()
