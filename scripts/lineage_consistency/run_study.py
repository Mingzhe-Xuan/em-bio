"""Slurm-only fixed shared-operator false-positive/power pilot."""
import argparse
from collections import Counter,defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/lineage-consistency-study-v1.json'))
    parser.add_argument('--temporal-input',type=Path,required=True)
    parser.add_argument('--bounded-input',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual consistency study requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact source required')
    import numpy as np
    from observations import load_pair,attach_replay_metadata
    from memory import simulate_memory,SimulationResourceLimit
    from emfm.models.lineage_consistency import ConsistencySettings,diagnose_common_operator
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started=perf_counter();plan=json.loads(args.plan.read_text())
    if plan['time_pair']!=[0,1]:raise NotImplementedError('Only preregistered first observed pair')
    settings=ConsistencySettings(**plan['diagnostic_settings']).validate()
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'lineage-consistency-study',args.run_id,
        estimated_output_bytes=128*1024**2,scratch_bytes=256*1024**2)
    def parent(path,spec,category):
        if path.is_symlink() or path.name!=spec['run_id'] or not path.resolve().is_relative_to(args.storage_root.resolve()/'runs'/category):
            raise ValueError('Exact owned parent path required')
        if sha256_file(path/'completed.json')!=spec['completion_sha256']:raise ValueError('Pinned completion required')
        record=json.loads((path/'completed.json').read_text())
        if not record['complete'] or record['source_commit']!=spec['source_commit'] or record['protocol_sha256']!=spec['protocol_sha256']:
            raise ValueError('Pinned source/protocol required')
        for name,info in record['artifacts'].items():
            file=path/name
            if Path(name).name!=name or file.is_symlink() or file.stat().st_size!=info['size'] or sha256_file(file)!=info['sha256']:
                raise ValueError('Full parent inventory required: '+name)
        return record
    parents={
        'temporal':parent(args.temporal_input,plan['temporal_input'],'lineage-temporal-finite'),
        'bounded':parent(args.bounded_input,plan['bounded_input'],'lineage-bounded-study')}
    (output/'input-receipt.json').write_text(json.dumps({'specs':{k:plan[k+'_input'] for k in parents},
        'parents':{k:{'source_commit':v['source_commit'],'protocol_sha256':v['protocol_sha256'],'artifacts':v['artifacts']} for k,v in parents.items()}},indent=2))
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
        'protocol_sha256':sha256_file(args.plan),'storage':storage,'versions':{p:version(p) for p in ('numpy','scipy')},
        'only_observed_pair_used_by_diagnostic':True,'biological_validation':False,'method_novelty_established':False}
    (output/'config.json').write_text(json.dumps(record,indent=2,allow_nan=False));rows=[];datasets=[]
    def evaluate(path,meta,stream):
        X,Y=load_pair(path);tick=perf_counter()
        diagnostic=diagnose_common_operator(X,Y,settings=settings)
        row={**meta,**diagnostic,'seconds':perf_counter()-tick}
        rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
        print(json.dumps({'dataset':meta['dataset_id'],'status':row['status'],'p_value':row['p_value']}),flush=True)
    with (output/'attempts.jsonl').open('w') as stream:
        for family,path,expected in [('temporal',args.temporal_input,50),('bounded',args.bounded_input,40)]:
            items=json.loads((path/'datasets.json').read_text())
            if family=='bounded':items=[item for item in items if item['stage']=='stress']
            else:
                baseline_rows=[json.loads(line) for line in (path/'attempts.jsonl').read_text().splitlines()]
                if len(baseline_rows)!=150:raise ValueError('All150 original baseline rows required')
                items=attach_replay_metadata(items,baseline_rows)
            if len(items)!=expected:raise ValueError('All90 original observations required')
            for item in items:
                if item.get('status')=='simulation_resource_failure':raise ValueError('Expected complete parent observations')
                meta={'dataset_id':family+'::'+item['dataset_id'],'family':family,'case':item['case'],
                    'clones':item['clones'],'replicate':item['replicate'],'seed':item['seed'],
                    'size_law':item.get('size_law','fixed-original'),'expected_common_operator':True,
                    'mechanism':'common_propagation','old_bidirectional_scope_not_reused':True}
                evaluate(path/(item['dataset_id']+'.npz'),meta,stream);datasets.append({**meta,'generation_repeated':False})
        new=plan['new'];index=0
        for mode in new['association_modes']:
            for capture in new['capture_cases']:
                for n in new['clone_counts']:
                    for rep in range(new['replicates']):
                        seed=new['seed']+index;index+=1
                        dataset_id=mode['id']+'--'+capture['id']+'-n'+str(n)+'-r'+str(rep)
                        meta={'dataset_id':dataset_id,'family':'new-memory','case':capture['id'],'clones':n,
                            'replicate':rep,'seed':seed,'size_law':'one-or-four','mechanism':mode['id'],
                            'expected_common_operator':mode['expected_common_operator']}
                        tick=perf_counter()
                        try:
                            arrays,details=simulate_memory(n,new['design'],mode['kind'],capture['capture'],seed,new['limits'])
                        except SimulationResourceLimit as error:
                            failure={**meta,'status':'simulation_resource_failure','error':str(error),
                                'seconds':perf_counter()-tick,'resampled_or_truncated':False,'p_value':None,
                                'reject_common_operator_at_alpha':None,'bootstrap_statistics':[]}
                            (output/(dataset_id+'-failure.json')).write_text(json.dumps(failure,indent=2))
                            rows.append(failure);datasets.append(failure);stream.write(json.dumps(failure)+'\n');stream.flush();continue
                        seconds=perf_counter()-tick;path=output/(dataset_id+'.npz');np.savez_compressed(path,**arrays)
                        evaluate(path,meta,stream);datasets.append({**meta,**details,'simulation_seconds':seconds,'generation_repeated':False})
    if len(rows)!=plan['planned_diagnostic_attempts'] or len(datasets)!=plan['planned_datasets']:
        raise ValueError('All130 diagnostic and dataset denominators required')
    counts=Counter(r['expected_common_operator'] for r in rows)
    if counts!={True:plan['expected_null_datasets'],False:plan['expected_alternative_datasets']}:
        raise ValueError('All110null/20alternative labels required')
    grouped=defaultdict(list)
    for row in rows:grouped[(row['family'],row['case'],row['size_law'],row['mechanism'],row['clones'],row['expected_common_operator'])].append(row)
    groups=[]
    for key,group in grouped.items():
        valid=[r for r in group if r.get('p_value') is not None]
        groups.append(dict(zip(('family','case','size_law','mechanism','clones','expected_common_operator'),key))|
            {'attempts':len(group),'valid_p_values':len(valid),'rejections':sum(r['reject_common_operator_at_alpha'] for r in valid),
             'statuses':dict(Counter(r['status'] for r in group)),
             'p_values':[r.get('p_value') for r in group],'seconds_all':[r['seconds'] for r in group]})
    summary={'datasets':len(datasets),'attempts':len(rows),'groups':groups,
        'expected_null_datasets':counts[True],'expected_alternative_datasets':counts[False],
        'statuses':dict(Counter(r['status'] for r in rows)),'null_rejections':sum(r.get('reject_common_operator_at_alpha') is True for r in rows if r['expected_common_operator']),
        'alternative_rejections':sum(r.get('reject_common_operator_at_alpha') is True for r in rows if not r['expected_common_operator']),
        'finite_sample_level_guaranteed':False,'biological_memory_identified':False,'method_novelty_established':False}
    (output/'datasets.json').write_text(json.dumps(datasets,indent=2,allow_nan=False))
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    complete={**record,'complete':True,'seconds':perf_counter()-started,'datasets':len(datasets),'attempts':len(rows),
        'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(complete,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'attempts':len(rows),'seconds':complete['seconds']}),flush=True)


if __name__=='__main__':main()
