"""Slurm-only separate private native CUDA asset runtime and actual GPU proof."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['asset-root','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['manifest-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual native asset extraction and GPU proof require Slurm and exact submitted source')
    import re,subprocess
    from emfm.data.download import sha256_file
    from emfm.infrastructure.driver_assets.resources import install_assets,validate_assets
    from emfm.infrastructure.external_baselines.resources import ensure_venv
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),a.storage_root)
    if a.asset_root.is_symlink() or not a.asset_root.resolve().is_relative_to(root/'cache/external-baselines'):
        raise ValueError('Owned task asset cache required')
    manifest_path=a.asset_root/'asset-manifest.json'
    if manifest_path.is_symlink() or sha256_file(manifest_path)!=a.manifest_sha256:raise ValueError('Exact submitted derivation manifest required')
    spec=json.loads((Path(__file__).resolve().parents[2]/'configs/external-cuda-native-runtime-v1.json').read_text())
    kernel=Path('/proc/driver/nvidia/version').read_text()
    if not re.search(r'\s'+re.escape(spec['kernel_driver'])+r'\s',kernel):raise ValueError('Actual unchanged native kernel version required')
    manifest=json.loads(manifest_path.read_text());validate_assets(a.asset_root,manifest,spec)
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'external-baseline-resources',a.run_id,estimated_output_bytes=2**20,scratch_bytes=512*2**20)
    target=ensure_venv(root/'environments/external-baselines-v1/cuda-native-580.178.04-assets-v1','cuda-native-580.178.04-assets-v1')
    library=target/'runtime/usr/lib/x86_64-linux-gnu';marker=target/'native-driver-extracted.json'
    if marker.exists():
        if json.loads(marker.read_text()).get('manifest_sha256')!=a.manifest_sha256:raise ValueError('Existing extraction belongs to another asset manifest')
        for name,record in manifest['files'].items():
            q=library/name
            if q.is_symlink() or q.stat().st_size!=record['size'] or sha256_file(q)!=record['sha256']:raise ValueError('Exact existing private raw asset required')
    else:
        if (target/'runtime').exists():raise FileExistsError('Retain incomplete previous extraction; no overwrite')
        extracted=install_assets(a.asset_root,manifest,library,spec)
        marker.write_text(json.dumps({**extracted,'manifest_sha256':a.manifest_sha256},indent=2))
    env=os.environ.copy();env['LD_LIBRARY_PATH']=str(library)+((':'+env['LD_LIBRARY_PATH']) if env.get('LD_LIBRARY_PATH') else '')
    code=r'''
import ctypes,json,torch,sys
from pathlib import Path
from emfm.infrastructure.external_baselines.driver import native_cuda_maps
cuda=ctypes.CDLL('libcuda.so.1');assert cuda.cuInit(0)==0
nvml=ctypes.CDLL('libnvidia-ml.so.1');assert nvml.nvmlInit_v2()==0
version=ctypes.create_string_buffer(128);assert nvml.nvmlSystemGetDriverVersion(version,128)==0
assert version.value.decode()=='580.178.04';assert nvml.nvmlShutdown()==0
assert torch.cuda.is_available() and torch.cuda.device_count()==1
x=torch.ones((128,128),device='cuda');y=x@x;torch.cuda.synchronize();assert float(y.sum())==2097152.
maps=Path('/proc/self/maps').read_text();native=native_cuda_maps(maps)
nvml_maps=[line for line in maps.splitlines() if line.split() and Path(line.split()[-1]).name.startswith('libnvidia-ml.so.')]
driver_maps=[line for line in maps.splitlines() if line.split() and Path(line.split()[-1]).name.startswith(('libnvidia-','libcuda.so.'))]
assert all(str(Path(sys.argv[1])) in line for line in driver_maps),driver_maps
print(json.dumps({'cuda_matrix_test_passed':True,'native_nvml_version':version.value.decode(),'gpu':torch.cuda.get_device_name(0),'capability':torch.cuda.get_device_capability(0),'libcuda_maps':native,'nvml_maps':nvml_maps,'native_driver_maps':driver_maps,'jit_compilation_tested':False}))
'''
    r=subprocess.run(['/home/xmz/projects/em-bio/.venv-fm/bin/python','-c',code,str(library)],capture_output=True,text=True,env=env,timeout=180)
    (output/'validation.json').write_text(json.dumps({'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr},indent=2))
    if r.returncode:raise RuntimeError('Optional private asset GPU proof failed: '+r.stderr[-2000:])
    result=json.loads(r.stdout.strip().splitlines()[-1])
    for name in ['libcuda_maps','nvml_maps']:
        if not result[name] or not all(str(library) in line for line in result[name]):raise ValueError('Actually mapped CUDA/NVML must use the private assets')
    record={'kernel_driver':spec['kernel_driver'],'package_sha256':spec['sha256'],'asset_manifest_sha256':a.manifest_sha256,
        'jit_compiler_libraries_included':False,**result,'libraries':{
            q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in library.iterdir() if q.is_file()}}
    (target/'native-driver-ready.json').write_text(json.dumps(record,indent=2))
    (output/'completed.json').write_text(json.dumps({'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],
        'complete':True,'storage':storage,'target':str(target),'validation':record},indent=2))
    print(json.dumps({'private_asset_gpu_proof_passed':True,'jit_compilation_tested':False,'target':str(target)}),flush=True)


if __name__=='__main__':main()
