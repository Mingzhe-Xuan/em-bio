"""Slurm-only unknown family-output likelihood pilot and held-out count scores."""
import argparse
from collections import Counter,defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/lineage-family-study-v1.json'))
    parser.add_argument('--storage-root',type=Path,required=True);parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual family study requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import numpy as np
    from common import simulate_dataset,load_enrolled,fit_one,oracle_score,SimulationResourceLimit
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started=perf_counter();plan=json.loads(args.plan.read_text());generation=plan['generation']
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'lineage-family-study',args.run_id,
        estimated_output_bytes=256*1024**2,scratch_bytes=256*1024**2)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
        'protocol_sha256':sha256_file(args.plan),'storage':storage,'versions':{p:version(p) for p in ('numpy','scipy')},
        'biological_validation':False,'foundation_model_comparison':False,'method_novelty_established':False}
    (output/'config.json').write_text(json.dumps(record,indent=2,allow_nan=False));rows=[];datasets=[];index=0
    with (output/'attempts.jsonl').open('w') as stream:
        for law in generation['initial_laws']:
            for case in generation['offspring_cases']:
                for n in generation['source_train_clone_counts']:
                    for rep in range(generation['replicates']):
                        seed=generation['seed']+index;index+=1
                        dataset_id=law['id']+'--'+case['id']+'-n'+str(n)+'-r'+str(rep)
                        meta={'dataset_id':dataset_id,'initial_law':law['id'],'case':case['id'],'source_train_clones':n,
                            'replicate':rep,'seed':seed};tick=perf_counter()
                        try:arrays=simulate_dataset(plan,law,case,n,seed)
                        except SimulationResourceLimit as error:
                            failure={**meta,'status':'simulation_resource_failure','error':str(error),'resampled_or_truncated':False}
                            (output/(dataset_id+'-failure.json')).write_text(json.dumps(failure,indent=2));datasets.append(failure)
                            for method in plan['methods']:
                                row={**failure,'method':method,'fit_seconds':0.,'test_nll':None,'candidate_test_nll':None}
                                rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
                            continue
                        simulation_seconds=perf_counter()-tick;path=output/(dataset_id+'.npz');np.savez_compressed(path,**arrays)
                        X,Y,D,train_info=load_enrolled(path,'train',plan['model_settings']['minimum_early_observed'])
                        TX,TY,TD,test_info=load_enrolled(path,'test',plan['model_settings']['minimum_early_observed'])
                        pending=[]
                        for method in plan['methods']:
                            fit,answer=fit_one((X,Y,D),(TX,TY,TD),method,plan)
                            artifact=dataset_id+'--'+method+'-fit.json';(output/artifact).write_text(json.dumps(fit,indent=2,allow_nan=False))
                            pending.append({**meta,**answer,'fit_artifact':artifact,
                                'train_enrolled':len(X),'test_enrolled':len(TX),
                                'train_late_zero_enrolled':train_info['late_zero_enrolled'],'test_late_zero_enrolled':test_info['late_zero_enrolled']})
                            print(json.dumps({'dataset':dataset_id,'method':method,'status':answer['status'],'seconds':answer['fit_seconds']}),flush=True)
                        oracle=oracle_score((TX,TY,TD),law,case,plan)
                        for row in pending:
                            row['oracle_test_nll']=oracle
                            row['excess_test_nll']=row['test_nll']-oracle if row['test_nll'] is not None else None
                            rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                        datasets.append({**meta,'simulation_seconds':simulation_seconds,'train':train_info,'test':test_info,
                            'true_effective_observed_family':case,'true_initial_law':law,'oracle_test_nll':oracle,
                            'truth_used_only_after_fitting':True,'resampled_or_truncated':False})
    if len(datasets)!=plan['planned_datasets'] or len(rows)!=plan['planned_fit_attempts']:raise ValueError('Every24dataset96fit denominator required')
    groups=defaultdict(list)
    for row in rows:groups[(row['initial_law'],row['case'],row['source_train_clones'],row['method'])].append(row)
    summary=[]
    for key,group in groups.items():
        scores=[r['test_nll'] for r in group if r['test_nll'] is not None]
        summary.append(dict(zip(('initial_law','case','source_train_clones','method'),key))|
            {'attempts':len(group),'scored_fits':len(scores),'mean_test_nll':float(np.mean(scores)) if scores else None,
             'statuses':dict(Counter(r['status'] for r in group)),'seconds_all':[r['fit_seconds'] for r in group]})
    (output/'datasets.json').write_text(json.dumps(datasets,indent=2,allow_nan=False))
    (output/'summary.json').write_text(json.dumps({'datasets':len(datasets),'attempts':len(rows),'groups':summary,
        'statuses':dict(Counter(r['status'] for r in rows)),'biological_validation':False,'foundation_model_comparison':False},indent=2,allow_nan=False))
    complete={**record,'complete':True,'seconds':perf_counter()-started,'datasets':len(datasets),'attempts':len(rows),
        'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(complete,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'attempts':len(rows),'seconds':complete['seconds']}),flush=True)


if __name__=='__main__':main()
