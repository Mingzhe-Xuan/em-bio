"""Prepare same-workload timings for two precisely declared later-ready baselines."""
import argparse,json,os,re,subprocess
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['request','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['request-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual original-producer validation and chained work require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run,validated_bundle
    from emfm.evaluation.efficiency.additional import METHODS,validate_baseline
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    root=validated_persistent_root(Path.cwd(),a.storage_root);repo=Path.cwd();code=Path(__file__).resolve().parents[2]
    if (a.request.is_symlink() or not a.request.resolve().is_relative_to(root/'cache/efficiency-v1')
            or sha256_file(a.request)!=a.request_sha256 or not re.fullmatch(r'[A-Za-z0-9_-]+',a.run_id)):
        raise ValueError('Exact owned immutable continuation request required')
    request=json.loads(a.request.read_text());base=Path(request['base_layout'])
    if (base.is_symlink() or not base.resolve().is_relative_to(root/'cache/efficiency-v1')
            or sha256_file(base)!=request['base_layout_sha256'] or set(request['baselines'])!=set(METHODS)
            or set(request['workers'])!=set(METHODS)):
        raise ValueError('Exact original complete-workload layout and both declared additional baselines required')
    layout=json.loads(base.read_text());input_spec=layout['input']
    index,input_done=validated_bundle(Path(input_spec['directory']),Path(input_spec['status']),input_spec['source'],input_spec['manifest_sha256'])
    if sha256_file(Path(input_spec['status']))!=input_spec['status_sha256']:raise ValueError('Exact original input terminal status required')
    audit={}
    for method in METHODS:
        spec=request['baselines'][method];folder,status=Path(spec['directory']),Path(spec['status'])
        if (folder.is_symlink() or not folder.resolve().is_relative_to(root/'runs/external-baseline-runs')
                or status.is_symlink() or not status.resolve().is_relative_to(repo/'logs')):
            raise ValueError('Only previously declared owned baseline producers allowed')
        pinned={**spec,'manifest_sha256':sha256_file(folder/'completed.json'),'status_sha256':sha256_file(status)}
        done=validated_method_run(folder,status,spec['source'],pinned['manifest_sha256'])
        audit[method]=validate_baseline(method,spec,done,json.loads((folder/'folds.json').read_text()),
            json.loads((folder/'summary.json').read_text()),index,input_spec)
        layout['statistical'][method]=pinned
        worker=request['workers'][method];python,rscript=Path(worker['python']),Path(worker['rscript'])
        if (not python.is_absolute() or not python.is_relative_to(repo) or not python.is_file()
                or not rscript.is_absolute() or not rscript.is_relative_to(root/'environments') or not rscript.is_file()
                or '..' in python.parts or '..' in rscript.parts):
            raise ValueError('Literal original method interpreter and Rscript paths required')
        layout.setdefault('statistical_python_by_method',{})[method]=str(python)
        layout.setdefault('rscript_by_method',{})[method]=str(rscript)
    output,storage=persistent_task_output(repo,a.storage_root,'deconvolution-efficiency-plans',a.run_id,
        estimated_output_bytes=4*2**20,scratch_bytes=8*2**20)
    cache=root/'cache/efficiency-v1/additional-plans'/a.run_id;cache.mkdir(parents=True,exist_ok=True)
    def immutable(path,value):
        payload=json.dumps(value,indent=2)
        if path.exists():
            if path.is_symlink() or path.read_text()!=payload:raise ValueError('An immutable continuation file cannot change')
        else:
            with path.open('x') as stream:stream.write(payload)
    layout_path=cache/'layout.json';immutable(layout_path,layout)
    controller=Path(request['controller_python']);cuda=Path(request['cuda_runtime'])
    if (not controller.is_file() or not controller.is_absolute() or not controller.is_relative_to(repo)
            or not cuda.is_dir() or not cuda.resolve().is_relative_to(root/'environments')):
        raise ValueError('Original controller environment and private CUDA runtime required')
    settings=json.loads((code/'configs/deconvolution-efficiency-v1.json').read_text())
    def submit(label,script,args,dependency,measured):
        command=['sbatch','--parsable','--job-name=emfm-'+label,'--nodelist='+request['node'],
            '--cpus-per-task='+str(settings['cpus_per_task'] if measured else 1),
            '--mem='+str(settings['host_memory_GiB'] if measured else 8)+'G','--time=24:00:00','--dependency='+dependency]
        if measured:command+=['--gres=gpu:1']
        command+=['scripts/external_baselines/slurm_snapshot.sh',a.expected_source,'--environment',str(controller)]
        if measured:command+=['--cuda-runtime',str(cuda)]
        command += [script,*args,'--storage-root',str(root),'--expected-source',a.expected_source,'--run-id',label]
        receipt=repo/'logs'/(label+'-submission.json')
        if receipt.exists():
            record=json.loads(receipt.read_text())
            if record.get('command')!=command or record.get('returncode')!=0 or not record.get('job_id'):
                raise ValueError('Existing submission receipt requires explicit audit, never blind resubmission')
        else:
            with receipt.open('x') as stream:
                result=subprocess.run(command,capture_output=True,text=True)
                record=dict(source=a.expected_source,command=command,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
                if not result.returncode:record['job_id']=result.stdout.strip().split(';')[0]
                stream.write(json.dumps(record,indent=2));stream.flush();os.fsync(stream.fileno())
            if record['returncode']:raise RuntimeError('Slurm refused the declared continuation: '+record['stderr'])
        return record['job_id']
    common=['--layout',str(layout_path),'--layout-sha256',sha256_file(layout_path),'--methods',*METHODS]
    warm_label=a.run_id+'-warm';warm=submit(warm_label,'scripts/efficiency/run.py',common+['--diagnostic-only','--diagnostic-mode','warm'],
        'afterok:'+os.environ['SLURM_JOB_ID'],True)
    diagnostic=[dict(job_id=warm,source=a.expected_source,directory=str(root/'runs/deconvolution-efficiency'/warm_label),
        status=str(repo/'logs'/('job-'+warm+'-status.json')),methods=list(METHODS))]
    plan=cache/'diagnostics.json';immutable(plan,diagnostic)
    formal_label=a.run_id+'-formal';formal=submit(formal_label,'scripts/efficiency/run.py',common+[
        '--diagnostics-plan',str(plan),'--diagnostics-plan-sha256',sha256_file(plan)],'afterok:'+warm,True)
    finish_request=dict(formal=dict(job_id=formal,source=a.expected_source,
        directory=str(root/'runs/deconvolution-efficiency'/formal_label),status=str(repo/'logs'/('job-'+formal+'-status.json'))),
        input={**input_spec,'job_id':input_done['job_id']})
    finish=cache/'finish-request.json';immutable(finish,finish_request)
    summary=submit(a.run_id+'-summary','scripts/efficiency/finish.py',['--request',str(finish),
        '--request-sha256',sha256_file(finish)],'afterok:'+formal,False)
    record=dict(source_commit=a.expected_source,job_id=os.environ['SLURM_JOB_ID'],request_sha256=a.request_sha256,
        storage=storage,full_original_baselines_verified=audit,layout_sha256=sha256_file(layout_path),
        methods=list(METHODS),warm_job=warm,formal_job=formal,summary_job=summary,
        formal_expected_blocks=24,separate_measurement_batch=True,same_original_protocol_and_workloads=True,
        actual_efficiency_results_completed=False)
    (output/'config.json').write_text(json.dumps(record,indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        'config.json':{'size':(output/'config.json').stat().st_size,'sha256':sha256_file(output/'config.json')}}},indent=2))
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
