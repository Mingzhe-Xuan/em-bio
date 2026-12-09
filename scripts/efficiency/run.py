"""Serial same-allocation timings on two frozen complete biological folds."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['layout','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['layout-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    p.add_argument('--diagnostic-only',action='store_true');p.add_argument('--diagnostic-mode',choices=['cold','warm'],default='cold')
    p.add_argument('--methods',nargs='+');p.add_argument('--blade-stochastic-profile',action='store_true')
    p.add_argument('--state-lora-stochastic-profile',action='store_true')
    p.add_argument('--native-extension-profile',choices=['original316-v1'])
    p.add_argument('--diagnostics-plan',type=Path);p.add_argument('--diagnostics-plan-sha256');a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:
        p.error('Actual native efficiency comparison requires Slurm and exact source')
    import csv,hashlib,platform,subprocess,sys,time,tempfile
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.biological_fm.cache import load_prepared
    from emfm.evaluation.external_baselines.io import validated_bundle,validated_method_run
    from emfm.evaluation.efficiency.telemetry import measure_process
    from emfm.evaluation.efficiency.comparison import first_original_folds,replay_outputs,selection_signature,summarize_timings
    from emfm.evaluation.efficiency.environment import worker_environment,method_subset,worker_temp_path
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    code=Path(__file__).resolve().parents[2];repo=Path.cwd();root=validated_persistent_root(repo,a.storage_root)
    settings=json.loads((code/'configs/deconvolution-efficiency-v1.json').read_text())
    if sha256_file(a.layout)!=a.layout_sha256:raise ValueError('Exact immutable workload/parent layout required')
    layout=json.loads(a.layout.read_text());started=time.perf_counter();validation=[]
    def parent(spec,category):
        folder,status=Path(spec['directory']),Path(spec['status'])
        if (folder.is_symlink() or status.is_symlink() or not folder.resolve().is_relative_to(root/'runs'/category)
                or not status.resolve().is_relative_to(repo/'logs') or sha256_file(status)!=spec['status_sha256']):
            raise ValueError('Owned original producer and exact immutable status required')
        d=validated_method_run(folder,status,spec['source'],spec['manifest_sha256']);validation.append(spec);return folder,d
    spec=layout['input'];folder,d=parent(spec,'external-baseline-inputs')
    index,_=validated_bundle(folder,Path(spec['status']),spec['source'],spec['manifest_sha256'])
    folds=first_original_folds(index,settings['datasets']);prepared,prep=parent(layout['prepared'],'deconvolution-biological-fm-inputs')
    prepared_spec=json.loads((code/'configs/deconvolution-biological-native-frozen-v1.json').read_text())['input_parent']
    if (prep['job_id']!=prepared_spec['job_id'] or prep['source_commit']!=prepared_spec['source']
            or layout['prepared']['manifest_sha256']!=prepared_spec['manifest_sha256']
            or layout['prepared']['status_sha256']!=prepared_spec['status_sha256']):raise ValueError('Exact original complete20 native input producer required')
    native_index,_=load_prepared(prepared,Path(layout['prepared']['status']),prepared_spec['source'],prepared_spec['manifest_sha256'])
    anchors={};methods=['shared_count4'];unavailable=[]
    for dataset in settings['datasets']:
        folder,d=parent(layout['primary'][dataset],'deconvolution-reference-uncertainty')
        with (folder/'anchor-query-scores.tsv').open(newline='') as stream:rows=list(csv.DictReader(stream,delimiter='\t'))
        item=next(r for r in folds if r['dataset']==dataset)
        r=next(r for r in rows if r['case_id']==item['fold'] and r['method']=='shared_count4')
        anchors[('shared_count4',dataset)]={'sample_ids':item['query_ids'],'qualified':r['qualified']=='True','predictions':{'':json.loads(r['prediction'])}}
        anchors[('shared_count4',dataset)]['predictions']['']=[anchors[('shared_count4',dataset)]['predictions']['']]
    for method in settings['statistical_methods']:
        if method not in layout['statistical']:
            unavailable.append({'method':method,'reason':'Original complete producer not ready in frozen layout; no substituted subset or timing'});continue
        folder,d=parent(layout['statistical'][method],'external-baseline-runs')
        if d['method']!=method or d['input_manifest_sha256']!=layout['input']['manifest_sha256']:
            raise ValueError('Same method/target/original source/calibration/query parent required')
        records=json.loads((folder/'folds.json').read_text());methods.append(method)
        if method=='blade-source-panel-rna' and a.blade_stochastic_profile:
            audit_folder,audit_done=parent(layout['blade_rna_audit'],'external-baseline-resources')
            if (layout['blade_rna_audit']['manifest_sha256']!=d['audit_manifest_sha256']
                    or audit_done['input_manifest_sha256']!=layout['input']['manifest_sha256']
                    or audit_done['source_statistics_only'] is not True or audit_done['no_evaluation_labels_read'] is not True):
                raise ValueError('Exact complete source-only BLADE retained RNA audit required')
            mass_audits=json.loads((audit_folder/'source-mass-audit.json').read_text())
        for item in folds:
            r=next(r for r in records if r['dataset']==item['dataset'] and r['fold']==item['fold'])
            path=folder/(item['directory']+'-predictions.npz')
            if path.exists():
                with np.load(path,allow_pickle=False) as z:predictions={'':z['prediction'].copy()};ids=z['ids'].copy()
            else:predictions={};ids=np.asarray(item['query_ids'])
            anchors[(method,item['dataset'])]={'sample_ids':ids,'qualified':r['qualified'],'predictions':predictions}
            if method=='blade-source-panel-rna' and a.blade_stochastic_profile:
                matched=[r for r in mass_audits if r['dataset']==item['dataset'] and r['fold']==item['fold']]
                if len(matched)!=1 or matched[0]['components']!=item['components']:raise ValueError('Exact original source audit type/fold axes required')
                anchors[(method,item['dataset'])]['source_mass_audit']=matched[0]
    extension=None;extension_sha=None;extension_directory=None
    if a.native_extension_profile:
        from emfm.evaluation.efficiency.original316 import PROFILE,MODEL,METHOD,owned_directory
        if (a.native_extension_profile!=PROFILE or a.methods not in [None,[METHOD]]
                or a.blade_stochastic_profile or a.state_lora_stochastic_profile):
            raise ValueError('Original316 extension is a separate frozen-only measurement batch')
        extension_path=code/'configs/deconvolution-efficiency-original316-v1.json'
        extension=json.loads(extension_path.read_text());extension_sha=sha256_file(extension_path)
        extension_directory=owned_directory(layout['original316_model_directory'],root)
    for model in ([MODEL] if extension else settings['native_models']):
        for adaptation in (['frozen'] if extension else ['frozen','lora' if model.startswith('state') else 'pseudo']):
            method=model+'|'+adaptation;category='biological-fm-native-'+adaptation
            folder,d=parent(layout['native'][method],category);methods.append(method)
            if extension:
                from emfm.evaluation.efficiency.original316 import validate_producer
                validate_producer(extension,layout['native'][method],d,json.loads((folder/'index.json').read_text()),
                    native_index,prepared_spec,extension_directory)
            else:
                pins=json.loads((code/('configs/deconvolution-biological-native-frozen-producers-v1.json' if adaptation=='frozen'
                    else 'configs/deconvolution-biological-native-adapted-producers-v1.json')).read_text())[model]
            if not extension and (d['model']!=model or d['original_cases']!=20 or d['evaluation_truth_loaded'] is not False
                    or layout['native'][method]['manifest_sha256']!=pins['manifest_sha256']
                    or layout['native'][method]['status_sha256']!=pins['status_sha256']):raise ValueError('Exact full original native/adapter producer required')
            for item in folds:
                with np.load(folder/item['directory']/'predictions.npz',allow_pickle=False) as z:
                    expected={'sample_ids':z['sample_ids'].copy(),'qualified':True,
                        'predictions':{k:z[k].copy() for k in z.files if k!='sample_ids'}}
                expected['selection']=json.loads((folder/item['directory']/'selection.json').read_text())
                if a.state_lora_stochastic_profile and adaptation=='lora':
                    from emfm.evaluation.efficiency.state_lora import input_digests,source_roles
                    base=Path(layout['native'][model+'|frozen']['directory'])/item['directory']
                    with np.load(base/'views.npz',allow_pickle=False) as z:source_views={k:z[k].copy() for k in z.files}
                    with np.load(base/'native_inputs.npz',allow_pickle=False) as z:source_tokens={k:z[k].copy() for k in z.files}
                    with np.load(prepared/item['directory']/'task.npz',allow_pickle=False) as z:task={k:z[k].copy() for k in z.files}
                    expected.update(native_input_sha256=input_digests(source_views,source_tokens),source_roles=source_roles(task),
                        scientific_files_sha256=d['scientific_files_sha256'],budget_sha256=d['budget_sha256'],
                        original_case_index=next(i for i,r in enumerate(native_index) if r['directory']==item['directory']))
                anchors[(method,item['dataset'])]=expected
    methods=method_subset(methods,[METHOD] if extension else a.methods)
    if a.blade_stochastic_profile and 'blade-source-panel-rna' not in methods:raise ValueError('Explicit BLADE stochastic profile needs its actual original workload')
    if a.state_lora_stochastic_profile:
        from emfm.evaluation.efficiency.state_lora import validate_probe
        if not any(m in ['state100m|lora','state600m|lora'] for m in methods):raise ValueError('Explicit State LoRA refit profile requires its actual workload')
        pins=json.loads((code/'configs/deconvolution-efficiency-state-lora-probes-v1.json').read_text())
        for model in ['state100m','state600m']:
            spec=layout['state_lora_probes'][model];fixed=pins[model]
            if (any(spec[k]!=fixed[k] for k in ['source','manifest_sha256','status_sha256'])
                    or Path(spec['directory']).name!=fixed['run_id']):raise ValueError('Exact predeclared original-model numerical refit probe required')
            folder,done=parent(spec,'efficiency-lora-probes')
            if done['job_id']!=fixed['job_id']:raise ValueError('Exact original numerical probe job required')
            proof=validate_probe(json.loads((folder/'summary.json').read_text()),model,atol=settings['replay_atol'])
            for item in folds:anchors[(model+'|lora',item['dataset'])]['state_lora_probe']=proof
    diagnostic_proof=None
    if not a.diagnostic_only:
        from emfm.evaluation.efficiency.diagnostics import check_coverage,check_runtime_modes
        if (a.diagnostics_plan is None or a.diagnostics_plan_sha256 is None
                or a.diagnostics_plan.is_symlink() or not a.diagnostics_plan.resolve().is_relative_to(root/'cache/efficiency-v1')
                or sha256_file(a.diagnostics_plan)!=a.diagnostics_plan_sha256):
            raise ValueError('Repeated profiling requires an exact complete prior diagnostic plan')
        plan=json.loads(a.diagnostics_plan.read_text());batches=[];proofs=[]
        current={json.dumps(s,sort_keys=True) for s in validation}
        for spec in plan:
            directory,status=Path(spec['directory']),Path(spec['status'])
            if (directory.is_symlink() or not directory.resolve().is_relative_to(root/'runs/deconvolution-efficiency')
                    or status.is_symlink() or not status.resolve().is_relative_to(repo/'logs')):
                raise ValueError('Owned exact diagnostic producers required')
            manifest=sha256_file(directory/'completed.json')
            done=validated_method_run(directory,status,spec['source'],manifest)
            cfg=json.loads((directory/'config.json').read_text())
            check_runtime_modes(spec['methods'],cfg,layout,a.blade_stochastic_profile,a.state_lora_stochastic_profile,
                a.native_extension_profile,extension_sha)
            if (done['job_id']!=spec['job_id'] or cfg['protocol_sha256']!=sha256_file(code/'configs/deconvolution-efficiency-v1.json')
                    or not {json.dumps(s,sort_keys=True) for s in cfg['validated_parents']}<=current):
                raise ValueError('Same original source/input parents and resource protocol required')
            batches.append((spec['methods'],cfg,json.loads((directory/'measurements.json').read_text())))
            proofs.append({**spec,'manifest_sha256':manifest,'status_sha256':sha256_file(status)})
        diagnostic_proof={**check_coverage(batches,methods,folds),'producers':proofs,'plan_sha256':a.diagnostics_plan_sha256}
    if int(os.environ.get('SLURM_CPUS_PER_TASK','0'))!=settings['cpus_per_task']:raise ValueError('Identical original12-worker CPU allocation required')
    if int(os.environ.get('SLURM_MEM_PER_NODE','0'))!=settings['host_memory_GiB']*1024:
        raise ValueError('Identical explicitly frozen Slurm host memory allocation required')
    preflight_seconds=time.perf_counter()-started
    output,storage=persistent_task_output(repo,a.storage_root,'deconvolution-efficiency',a.run_id,estimated_output_bytes=16*2**30,scratch_bytes=2**30)
    hardware={'hostname':platform.node(),'platform':platform.platform(),'cpu_affinity':sorted(os.sched_getaffinity(0)),
        'Slurm_CPUS_PER_TASK':os.environ['SLURM_CPUS_PER_TASK'],'controller_python':sys.version,
        'Slurm_MEM_PER_NODE_MiB':int(os.environ['SLURM_MEM_PER_NODE']),
        'thread_limits':{n:os.environ.get(n) for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']},
        'concurrent_jobs_at_start':subprocess.check_output(['squeue','-h','-w',platform.node(),'-o','%A %T %C %j'],text=True),
        'lscpu':subprocess.check_output(['lscpu'],text=True),
        'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True),
        'shared_node_not_a_claim_of_exclusive_physical_host':True}
    (output/'hardware.json').write_text(json.dumps(hardware,indent=2))
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'storage':storage,
        'protocol_sha256':sha256_file(code/'configs/deconvolution-efficiency-v1.json'),'layout_sha256':a.layout_sha256,
        'diagnostic_only':a.diagnostic_only,'diagnostic_mode':a.diagnostic_mode if a.diagnostic_only else None,
        'preflight_integrity_seconds_excluded':preflight_seconds,
        'validated_parents':validation,'unavailable_methods':unavailable,'methods':methods,'workloads':folds,
        'explicit_method_subset':a.methods,
        'state_query_mode':layout.get('state_query_mode','independent-query'),
        'explicit_blade_stochastic_profile':a.blade_stochastic_profile,
        'explicit_state_lora_stochastic_profile':a.state_lora_stochastic_profile,
        'complete_prior_diagnostic_proof':diagnostic_proof,
        'serialized_within_same_allocation':True,'evaluation_truth_loaded_by_workers':False}
    if extension:
        record.update(native_extension_profile=a.native_extension_profile,native_extension_protocol_sha256=extension_sha,
                      native_extension_model_directory=extension_directory)
    scratch=tempfile.TemporaryDirectory(prefix='emfm-e-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp')
    if Path(scratch.name).is_symlink() or Path(scratch.name).stat().st_uid!=os.getuid():raise ValueError('Only task-owned local IPC scratch allowed')
    record['worker_scratch']={'root':scratch.name,'purpose':'Short local TMPDIR for multiprocessing IPC, not result/checkpoint storage',
        'maximum_worker_TMPDIR_UTF8_bytes':60,'persistent_results_unchanged':True}
    (output/'config.json').write_text(json.dumps(record,indent=2));blocks=[]
    for method in methods:
        for item in folds:
            if a.diagnostic_only:blocks.append((method,item,a.diagnostic_mode,0))
            else:
                for repeat in range(settings['cold_repeats']):blocks.append((method,item,'cold',repeat))
                blocks.append((method,item,'warm',0))
    np.random.default_rng(settings['random_order_seed']).shuffle(blocks)
    (output/'schedule.json').write_text(json.dumps([dict(method=m,dataset=i['dataset'],fold=i['fold'],mode=mode,repeat=r) for m,i,mode,r in blocks],indent=2))
    rows=[]
    for position,(method,item,mode,repeat) in enumerate(blocks):
        trial=output/('trial-'+str(position).zfill(4));trial.mkdir();destination=trial/'worker';destination.mkdir()
        native='|' in method;dataset=item['dataset'];worker_item=(next(r for r in native_index if r['directory']==item['directory']) if native else item)
        item_path=trial/'item.json';item_path.write_text(json.dumps(worker_item,indent=2))
        executable=worker_environment(layout,method)
        if not Path(executable).is_file():raise ValueError('Original literal worker interpreter does not exist')
        script='pipeline_worker.py' if native or method=='shared_count4' else 'statistical_worker.py'
        args=[executable,str(code/'scripts/efficiency'/script),'--input',str(prepared if native else Path(layout['input']['directory'])),
            '--item',str(item_path),'--output',str(destination),'--method',method,'--mode',mode,'--expected-source',a.expected_source]
        if native:
            args+=['--case-index',str(next(i for i,r in enumerate(native_index) if r['directory']==item['directory']))]
            if method.startswith('state'):args+=['--state-query-mode',layout.get('state_query_mode','independent-query')]
            if a.state_lora_stochastic_profile and method in ['state100m|lora','state600m|lora']:args+=['--state-lora-budget-audit']
            if extension:args+=['--native-extension-profile',a.native_extension_profile,'--native-extension-model-directory',extension_directory]
        elif method!='shared_count4':
            for key in ['source-cache','archive-cache','rscript']:
                value=layout.get('rscript_by_method',{}).get(method,layout['rscript']) if key=='rscript' else layout[key.replace('-','_')]
                args+=['--'+key,value]
        env=os.environ.copy();temporary=Path(worker_temp_path(scratch.name,position));temporary.mkdir(mode=0o700);env['TMPDIR']=str(temporary)
        env['R_MAKEVARS_USER']=layout['r_makevars']
        run=measure_process(args,stdout=trial/'stdout.txt',stderr=trial/'stderr.txt',timeout=settings['per_process_timeout_seconds'],env=env,cwd=repo)
        row=dict(method=method,dataset=dataset,fold=item['fold'],mode=mode,repeat=repeat,trial=trial.name,process=run,accepted=False)
        if run['complete']:
            try:
                report=json.loads((destination/'timings.json').read_text());row['report']=report
                with np.load(destination/'outputs.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
                expected=anchors[(method,dataset)]
                selection=json.loads((destination/'selection.json').read_text()) if native else None
                if method=='blade-source-panel-rna' and a.blade_stochastic_profile:
                    from emfm.evaluation.efficiency.stochastic import validate_blade_stochastic
                    details={r['label']:json.loads((destination/(r['label']+'-author.json')).read_text()) for r in report['calls']}
                    row['replay']=validate_blade_stochastic(report,arrays,expected,details)
                elif a.state_lora_stochastic_profile and method in ['state100m|lora','state600m|lora']:
                    from emfm.evaluation.efficiency.state_lora import validate_refit
                    row['replay']=validate_refit(report,arrays,expected,selection,atol=settings['replay_atol'],rtol=settings['replay_rtol'])
                else:
                    row['replay']=replay_outputs(report,arrays,expected,
                        atol=settings['primary_replay_atol'] if method=='shared_count4' else settings['replay_atol'],rtol=settings['replay_rtol'])
                if native and not (a.state_lora_stochastic_profile and method in ['state100m|lora','state600m|lora']):
                    if selection_signature(selection)!=selection_signature(expected['selection']):raise ValueError('Original training-selected views and hyperparameters must replay')
                row['accepted']=row['replay']['valid_efficiency_observation'] and all(s['complete'] for s in report['stages'])
            except (ValueError,AssertionError,KeyError,OSError) as exc:row['replay_error']=type(exc).__name__+': '+str(exc)
        rows.append(row);(output/'measurements.json').write_text(json.dumps(rows,indent=2))
        (output/'progress.json').write_text(json.dumps({'completed_blocks':len(rows),'planned_blocks':len(blocks),'accepted_blocks':sum(r['accepted'] for r in rows)}))
        print('ACTUAL_EFFICIENCY_BLOCK',position,method,dataset,mode,run['complete'],row['accepted'],flush=True)
    summary={'diagnostic_only':a.diagnostic_only,'results':summarize_timings(rows),'unavailable_methods':unavailable,
        'all_scheduled_blocks_complete_and_replayed':all(r['accepted'] for r in rows),'scheduled_blocks':len(blocks),
        'accepted_blocks':sum(r['accepted'] for r in rows),'finite_workload_not_full_benchmark_cost':True}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'complete':True,'artifacts':{
        q.relative_to(output).as_posix():{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.rglob('*') if q.is_file()}},indent=2))
    scratch.cleanup()
    print(json.dumps({'output':str(output),'summary':summary}),flush=True)


if __name__=='__main__':main()
