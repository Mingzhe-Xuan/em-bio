"""Validate the declared full original316 producer before queuing matched timings."""
import argparse,json,os,re,subprocess
from pathlib import Path


def immutable(path,value):
    payload=json.dumps(value,indent=2)
    if path.exists():
        if path.is_symlink() or path.read_text()!=payload:raise ValueError('Frozen continuation file cannot change')
    else:
        with path.open('x') as stream:stream.write(payload)


def check_declared_producer(extension,spec):
    fixed=extension['producer']
    if (spec['source']!=fixed['source'] or spec['job_id']!=fixed['job_id']
            or Path(spec['directory']).name!=fixed['run_id']
            or Path(spec['status']).name!='job-'+fixed['job_id']+'-status.json'):
        raise ValueError('Only the predeclared original316 full producer may continue')


def queue_chain(*,submit,cache,label,source,root,repo,layout_path,layout_sha,input_spec):
    """An injected submitter keeps the exact chain independently testable."""
    from emfm.data.download import sha256_file
    from emfm.evaluation.efficiency.original316 import METHOD,PROFILE
    common=['--layout',str(layout_path),'--layout-sha256',layout_sha,'--native-extension-profile',PROFILE]
    warm_label=label+'-warm'
    warm=submit(warm_label,'scripts/efficiency/run.py',common+['--diagnostic-only','--diagnostic-mode','warm'],
                'afterok:'+os.environ['SLURM_JOB_ID'],True)
    plan=cache/'diagnostics.json'
    immutable(plan,[dict(job_id=warm,source=source,directory=str(root/'runs/deconvolution-efficiency'/warm_label),
        status=str(repo/'logs'/('job-'+warm+'-status.json')),methods=[METHOD])])
    formal_label=label+'-formal'
    formal=submit(formal_label,'scripts/efficiency/run.py',common+['--diagnostics-plan',str(plan),
        '--diagnostics-plan-sha256',sha256_file(plan)],'afterok:'+warm,True)
    request=cache/'finish-request.json'
    immutable(request,dict(formal=dict(job_id=formal,source=source,directory=str(root/'runs/deconvolution-efficiency'/formal_label),
        status=str(repo/'logs'/('job-'+formal+'-status.json'))),input=input_spec))
    summary=submit(label+'-summary','scripts/efficiency/finish.py',['--request',str(request),
        '--request-sha256',sha256_file(request)],'afterok:'+formal,False)
    return dict(warm_job=warm,formal_job=formal,summary_job=summary,formal_expected_blocks=12,
                methods=[METHOD],actual_efficiency_results_completed=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['request','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['request-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual native-producer validation and chained measurements require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.data.biological_fm.cache import load_prepared
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.efficiency.original316 import MODEL,METHOD,owned_directory,validate_producer
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    repo=Path.cwd();root=validated_persistent_root(repo,a.storage_root);code=Path(__file__).resolve().parents[2]
    def owned(path,parent):
        path=Path(path)
        if (not path.is_absolute() or '..' in path.parts or path.is_symlink()
                or not path.resolve().is_relative_to(parent)):
            raise ValueError('Only exact owned original continuation paths allowed')
        return path
    request=owned(a.request,root/'cache/efficiency-v1')
    if sha256_file(request)!=a.request_sha256 or not re.fullmatch(r'[A-Za-z0-9_-]+',a.run_id):
        raise ValueError('Exact immutable request and safe run ID required')
    request=json.loads(request.read_text());base=owned(request['base_layout'],root/'cache/efficiency-v1')
    if sha256_file(base)!=request['base_layout_sha256']:raise ValueError('Exact original workload layout required')
    layout=json.loads(base.read_text());extension=json.loads((code/'configs/deconvolution-efficiency-original316-v1.json').read_text())
    spec=request['producer'];folder=owned(spec['directory'],root/'runs/biological-fm-native-frozen');status=owned(spec['status'],repo/'logs')
    check_declared_producer(extension,spec)
    pinned={**spec,'manifest_sha256':sha256_file(folder/'completed.json'),'status_sha256':sha256_file(status)}
    done=validated_method_run(folder,status,spec['source'],pinned['manifest_sha256'])
    prepared_spec=json.loads((code/extension['native_plan']).read_text())['input_parent'];prepared=layout['prepared']
    if (prepared['source']!=prepared_spec['source'] or prepared['manifest_sha256']!=prepared_spec['manifest_sha256']
            or prepared['status_sha256']!=prepared_spec['status_sha256']):raise ValueError('Exact original20 native input producer required')
    prepared_directory=owned(prepared['directory'],root/'runs/deconvolution-biological-fm-inputs')
    prepared_status=owned(prepared['status'],repo/'logs')
    if sha256_file(prepared_status)!=prepared_spec['status_sha256']:raise ValueError('Exact original prepared terminal record required')
    index,prep=load_prepared(prepared_directory,prepared_status,prepared_spec['source'],prepared_spec['manifest_sha256'])
    directory=owned_directory(request['model_directory'],root)
    validate_producer(extension,pinned,done,json.loads((folder/'index.json').read_text()),index,prepared_spec,directory)
    layout['native'][METHOD]=pinned;layout['original316_model_directory']=directory
    interpreter=owned(request['native_python'],repo);controller=owned(request['controller_python'],repo)
    cuda=owned(request['cuda_runtime'],root/'environments')
    if not interpreter.is_file() or not controller.is_file() or not cuda.is_dir():raise ValueError('Original literal environments required')
    layout.setdefault('native_python_by_model',{})[MODEL]=str(interpreter)
    output,storage=persistent_task_output(repo,a.storage_root,'deconvolution-efficiency-plans',a.run_id,
        estimated_output_bytes=4*2**20,scratch_bytes=8*2**20)
    cache=root/'cache/efficiency-v1/original316-plans'/a.run_id;cache.mkdir(parents=True,exist_ok=True)
    layout_path=cache/'layout.json';immutable(layout_path,layout)
    settings=json.loads((code/'configs/deconvolution-efficiency-v1.json').read_text())
    def submit(label,script,args,dependency,measured):
        command=['sbatch','--parsable','--job-name=emfm-'+label,'--nodelist='+request['node'],
            '--cpus-per-task='+str(settings['cpus_per_task'] if measured else 1),
            '--mem='+str(settings['host_memory_GiB'] if measured else 8)+'G','--time=24:00:00','--dependency='+dependency]
        if measured:command+=['--gres=gpu:1']
        command+=['scripts/external_baselines/slurm_snapshot.sh',a.expected_source,'--environment',str(controller)]
        if measured:command+=['--cuda-runtime',str(cuda)]
        command+=[script,*args,'--storage-root',str(root),'--expected-source',a.expected_source,'--run-id',label]
        receipt=repo/'logs'/(label+'-submission.json')
        if receipt.exists():
            result=json.loads(receipt.read_text())
            if result.get('command')!=command or result.get('returncode')!=0 or not result.get('job_id'):
                raise ValueError('Existing exact receipt requires audit, never blind resubmission')
        else:
            with receipt.open('x') as stream:
                completed=subprocess.run(command,capture_output=True,text=True)
                result=dict(source=a.expected_source,command=command,returncode=completed.returncode,stdout=completed.stdout,stderr=completed.stderr)
                if not completed.returncode:result['job_id']=completed.stdout.strip().split(';')[0]
                stream.write(json.dumps(result,indent=2));stream.flush();os.fsync(stream.fileno())
            if result['returncode']:raise RuntimeError('Slurm refused the declared continuation: '+result['stderr'])
        return result['job_id']
    original=layout['input'];original_directory=owned(original['directory'],root/'runs/external-baseline-inputs')
    original_status=owned(original['status'],repo/'logs')
    if sha256_file(original_status)!=original['status_sha256']:raise ValueError('Exact original evaluation-input terminal record required')
    input_done=validated_method_run(original_directory,original_status,original['source'],original['manifest_sha256'])
    input_spec={**original,'job_id':input_done['job_id']}
    jobs=queue_chain(submit=submit,cache=cache,label=a.run_id,source=a.expected_source,root=root,repo=repo,
        layout_path=layout_path,layout_sha=sha256_file(layout_path),input_spec=input_spec)
    record=dict(source_commit=a.expected_source,job_id=os.environ['SLURM_JOB_ID'],request_sha256=a.request_sha256,
        storage=storage,original316_producer=pinned,layout_sha256=sha256_file(layout_path),
        all20_original_native_cases_verified=True,separate_measurement_batch=True,**jobs)
    (output/'config.json').write_text(json.dumps(record,indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        'config.json':{'size':(output/'config.json').stat().st_size,'sha256':sha256_file(output/'config.json')}}},indent=2))
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
