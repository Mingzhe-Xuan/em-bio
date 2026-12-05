"""Slurm-only fixed count-bin exploration and independent confirmation."""
import argparse
from collections import Counter,defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/lineage-binned-study-v1.json'))
    for family in ('temporal','bounded','consistency'):parser.add_argument('--'+family+'-input',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True);parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual binned study requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact source required')
    import numpy as np
    from common import prior_module,load_observed_pair,parent_observation_path,evaluate_pair,assert_original_replay,confirmation_design
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started=perf_counter();plan=json.loads(args.plan.read_text())
    if plan['time_pair']!=[0,1]:raise NotImplementedError('Only fixed first observed time pair')
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'lineage-binned-study',args.run_id,
        estimated_output_bytes=256*1024**2,scratch_bytes=256*1024**2)
    paths={family:getattr(args,family+'_input') for family in ('temporal','bounded','consistency')}
    categories={'temporal':'lineage-temporal-finite','bounded':'lineage-bounded-study','consistency':'lineage-consistency-study'}
    parents={}
    for family,path in paths.items():
        spec=plan[family+'_input']
        if path.is_symlink() or path.name!=spec['run_id'] or not path.resolve().is_relative_to(args.storage_root.resolve()/'runs'/categories[family]):
            raise ValueError('Exact owned parent path required')
        if sha256_file(path/'completed.json')!=spec['completion_sha256']:raise ValueError('Pinned parent completion required')
        parent=json.loads((path/'completed.json').read_text())
        if not parent['complete'] or parent['source_commit']!=spec['source_commit'] or parent['protocol_sha256']!=spec['protocol_sha256']:
            raise ValueError('Pinned parent source/protocol required')
        for name,info in parent['artifacts'].items():
            file=path/name
            if Path(name).name!=name or file.is_symlink() or file.stat().st_size!=info['size'] or sha256_file(file)!=info['sha256']:
                raise ValueError('Full parent inventory required: '+name)
        parents[family]=parent
    receipt={family:{'spec':plan[family+'_input'],'artifacts':parent['artifacts']} for family,parent in parents.items()}
    (output/'input-receipt.json').write_text(json.dumps(receipt,indent=2))
    old_bytes=(paths['consistency']/'attempts.jsonl').read_bytes()
    old=[json.loads(line) for line in old_bytes.decode().splitlines()]
    old_datasets=json.loads((paths['consistency']/'datasets.json').read_text())
    if len(old)!=130 or len(old_datasets)!=130 or len({r['dataset_id'] for r in old})!=130:
        raise ValueError('Every original130 denominator required')
    old_by_id={r['dataset_id']:r for r in old};(output/'prior-smooth-results.jsonl').write_bytes(old_bytes)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
        'protocol_sha256':sha256_file(args.plan),'storage':storage,'versions':{p:version(p) for p in ('numpy','scipy')},
        'biological_validation':False,'method_novelty_established':False,'variants_selected_by_truth':False}
    (output/'config.json').write_text(json.dumps(record,indent=2,allow_nan=False));rows=[];datasets=[]
    def evaluate(path,meta,stream,prior=None):
        X,Y=load_observed_pair(path)
        for variant in plan['variants']:
            answer=evaluate_pair(X,Y,variant,plan['diagnostic_settings'])
            if prior is not None and variant['family']=='original_smooth':assert_original_replay(answer,prior)
            row={**meta,**answer};rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            print(json.dumps({'dataset':meta['dataset_id'],'variant':variant['id'],'status':row['status'],'p_value':row['p_value']}),flush=True)
    generator=prior_module('memory');new=plan['confirmation'];index=0
    parent_new=parents['consistency']['protocol']['new']
    with (output/'attempts.jsonl').open('w') as stream:
        for item in old_datasets:
            keys=('dataset_id','family','case','clones','replicate','seed','size_law','expected_common_operator','mechanism')
            meta={k:item[k] for k in keys};meta['stage']='exploration'
            evaluate(parent_observation_path(meta,paths),meta,stream,old_by_id[item['dataset_id']])
            datasets.append({**meta,'generation_repeated':False})
        for scenario in new['scenarios']:
            design=confirmation_design(parent_new['design'],scenario,new)
            for capture in parent_new['capture_cases']:
                for n in new['clone_counts']:
                    for rep in range(scenario['replicates']):
                        seed=new['seed']+index;index+=1
                        dataset_id='confirm--'+scenario['id']+'--'+capture['id']+'-n'+str(n)+'-r'+str(rep)
                        meta={'dataset_id':dataset_id,'stage':'confirmation','family':'new-confirmation','case':capture['id'],
                            'clones':n,'replicate':rep,'seed':seed,'size_law':'one-or-four',
                            'mechanism':scenario['id'],'expected_common_operator':scenario['expected_common_operator']}
                        tick=perf_counter()
                        try:arrays,details=generator.simulate_memory(n,design,scenario['association'],capture['capture'],seed,new['limits'])
                        except generator.SimulationResourceLimit as error:
                            failure={**meta,'status':'simulation_resource_failure','error':str(error),
                                'seconds':perf_counter()-tick,'resampled_or_truncated':False}
                            (output/(dataset_id+'-failure.json')).write_text(json.dumps(failure,indent=2));datasets.append(failure)
                            for variant in plan['variants']:
                                row={**failure,'variant':variant['id'],'p_value':None,'statistic':None,
                                    'reject_common_operator_at_alpha':None,'bootstrap_reference_tail_fraction':None,'bootstrap_statistics':[]}
                                rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
                            continue
                        seconds=perf_counter()-tick;path=output/(dataset_id+'.npz');np.savez_compressed(path,**arrays)
                        evaluate(path,meta,stream);datasets.append({**meta,**details,'simulation_seconds':seconds,'generation_repeated':False})
    if len(rows)!=plan['planned_diagnostic_attempts'] or len(datasets)!=plan['planned_datasets']:
        raise ValueError('All330dataset/990attempt denominators required')
    confirmation=[d for d in datasets if d['stage']=='confirmation']
    if Counter(d['expected_common_operator'] for d in confirmation)!={True:120,False:80}:raise ValueError('Confirmation120Null80Alt required')
    grouped=defaultdict(list)
    for r in rows:grouped[(r['stage'],r['family'],r['mechanism'],r['case'],r['size_law'],r['clones'],r['expected_common_operator'],r['variant'])].append(r)
    groups=[]
    for key,group in grouped.items():
        valid=[r for r in group if r['p_value'] is not None];reference=[r for r in group if r['bootstrap_reference_tail_fraction'] is not None]
        groups.append(dict(zip(('stage','family','mechanism','case','size_law','clones','expected_common_operator','variant'),key))|
            {'attempts':len(group),'interpretable_p_values':len(valid),'rejections':sum(r['reject_common_operator_at_alpha'] for r in valid),
             'reference_tail_values':len(reference),'reference_tail_at_or_below_alpha':sum(r['bootstrap_reference_tail_fraction']<=plan['diagnostic_settings']['alpha'] for r in reference),
             'statuses':dict(Counter(r['status'] for r in group)),'p_values':[r['p_value'] for r in group]})
    summary={'datasets':len(datasets),'attempts':len(rows),'groups':groups,'stages':dict(Counter(r['stage'] for r in rows)),
        'statuses':dict(Counter(r['status'] for r in rows)),'primary_variant':plan['primary_variant'],
        'exploration_only_for_old130':True,'confirmation_generation_independent':True,
        'finite_sample_level_guaranteed':False,'biological_memory_identified':False,'method_novelty_established':False}
    (output/'datasets.json').write_text(json.dumps(datasets,indent=2,allow_nan=False))
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    complete={**record,'complete':True,'seconds':perf_counter()-started,'datasets':len(datasets),'attempts':len(rows),
        'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(complete,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'attempts':len(rows),'seconds':complete['seconds']}),flush=True)


if __name__=='__main__':main()
