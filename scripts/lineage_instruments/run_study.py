"""Slurm-only fixed bounded-instrument replay and mean-matched size stress."""
import argparse
from collections import Counter,defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/lineage-bounded-study-v1.json'))
    parser.add_argument('--temporal-input',type=Path,required=True)
    parser.add_argument('--raw-input',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual bounded study requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import numpy as np
    from common import evaluate_observations,load_observations,tables,prior_module
    from stress import simulate_size_stress,expected_multiplier,SimulationResourceLimit
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started=perf_counter();plan=json.loads(args.plan.read_text())
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'lineage-bounded-study',args.run_id,
        estimated_output_bytes=512*1024**2,scratch_bytes=256*1024**2)
    def parent(path,spec,category):
        if path.is_symlink() or path.name!=spec['run_id'] or not path.resolve().is_relative_to(args.storage_root.resolve()/'runs'/category):
            raise ValueError('Exact owned parent run required')
        if sha256_file(path/'completed.json')!=spec['completion_sha256']:raise ValueError('Pinned parent completion required')
        value=json.loads((path/'completed.json').read_text())
        if not value['complete'] or value['source_commit']!=spec['source_commit'] or value['protocol_sha256']!=spec['protocol_sha256']:
            raise ValueError('Pinned parent source/protocol required')
        for name,info in value['artifacts'].items():
            file=path/name
            if Path(name).name!=name or file.is_symlink() or file.stat().st_size!=info['size'] or sha256_file(file)!=info['sha256']:
                raise ValueError('Full parent inventory required: '+name)
        return value
    temporal=parent(args.temporal_input,plan['temporal_input'],'lineage-temporal-finite')
    raw=parent(args.raw_input,plan['raw_input'],'lineage-raw-pair-replay')
    old_bytes=(args.temporal_input/'attempts.jsonl').read_bytes();raw_bytes=(args.raw_input/'attempts.jsonl').read_bytes()
    if (args.raw_input/'prior-baselines.jsonl').read_bytes()!=old_bytes:raise ValueError('All old baseline bytes required')
    old_rows=[json.loads(line) for line in old_bytes.decode().splitlines()];raw_rows=[json.loads(line) for line in raw_bytes.decode().splitlines()]
    old={r['dataset_id']:r for r in old_rows if r['method']=='corrected-union'}
    datasets=json.loads((args.temporal_input/'datasets.json').read_text())
    if len(old_rows)!=150 or len(raw_rows)!=200 or len(old)!=50 or len(datasets)!=50:raise ValueError('Original denominators required')
    (output/'prior-temporal-baselines.jsonl').write_bytes(old_bytes);(output/'prior-raw-methods.jsonl').write_bytes(raw_bytes)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
        'protocol_sha256':sha256_file(args.plan),'storage':storage,'versions':{p:version(p) for p in ('numpy','scipy')},
        'biological_validation':False,'offset_selected_by_truth':False,'only_observed_arrays_used_for_fit':True}
    (output/'config.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    (output/'input-receipt.json').write_text(json.dumps({'temporal':{'path':str(args.temporal_input),'spec':plan['temporal_input'],
        'artifacts':temporal['artifacts']},'raw':{'path':str(args.raw_input),'spec':plan['raw_input'],'artifacts':raw['artifacts']}},indent=2))
    base=temporal['protocol'];lags=[base['intervals'][0],sum(base['intervals'])]
    raw_settings=raw['protocol']['common_settings'];rows=[];dataset_records=[]
    def evaluate(snapshot,meta,variants,stream):
        for variant in variants:
            for answer in evaluate_observations(snapshot,variant,lags,raw_settings):
                if answer['solver'] not in plan['solvers']:continue
                fit=answer.pop('fit');gap=fit.get('spectral_gap')
                error=abs(gap-meta['truth_gap']) if gap is not None and meta['valid_model_scope'] else None
                row={**meta,'variant':variant['id'],'method':variant['id']+'::'+answer['solver'],
                     'status':fit['status'],'spectral_gap':gap,'absolute_error':error,'fit':fit,**answer}
                rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                print(json.dumps({'dataset':meta['dataset_id'],'method':row['method'],'status':fit['status']}),flush=True)
    with (output/'attempts.jsonl').open('w') as stream:
        for item in datasets:
            reference=old[item['dataset_id']];snapshot=load_observations(args.temporal_input/(item['dataset_id']+'.npz'))
            original=tables(snapshot,{'id':'raw'})
            for i,pair in enumerate(original):
                if not np.array_equal(pair['G'],reference['operator_pairs'][i]['G']) or not np.array_equal(pair['H'],reference['operator_pairs'][i]['H']):
                    raise ValueError('Original50 observations/pairs must match')
            meta={'stage':'replay','dataset_id':item['dataset_id'],'case':reference['case'],'size_law':'fixed-original',
                  'clones':reference['clones'],'replicate':reference['replicate'],'seed':reference['seed'],
                  'truth_gap':reference['truth_gap'],'valid_model_scope':reference['constant_bidirectional_model_valid'] and reference['truth_gap'] is not None}
            evaluate(snapshot,meta,plan['variants'],stream);dataset_records.append({**meta,'generation_repeated':False})
        stress_plan=plan['stress'];means=[expected_multiplier(law) for law in stress_plan['size_laws']]
        if not np.isclose(means[0],means[1],atol=1e-14,rtol=0):raise ValueError('Predeclared size means must match')
        source=prior_module('lineage_temporal/simulation.py','bounded_truth_generator');index=0
        for case_id in stress_plan['source_case_ids']:
            case=next(c for c in base['cases'] if c['id']==case_id)
            truth=float(np.ptp(np.linalg.eigvals(source.mean_generator(case['rates'])).real))
            for law in stress_plan['size_laws']:
                for n in stress_plan['clone_counts']:
                    for rep in range(stress_plan['replicates']):
                        seed=stress_plan['seed']+index;index+=1
                        dataset_id=case_id+'--'+law['id']+'-n'+str(n)+'-r'+str(rep)
                        meta={'stage':'stress','dataset_id':dataset_id,'case':case_id,'size_law':law['id'],
                              'clones':n,'replicate':rep,'seed':seed,'truth_gap':truth,
                              'valid_model_scope':case['constant_bidirectional_model_valid'] and 'second_interval_rates' not in case}
                        variants=[stress_plan['raw_control'],*plan['variants']];tick=perf_counter()
                        try:
                            arrays,diagnostic=simulate_size_stress(n,case,base,law,seed,stress_plan['limits'])
                        except SimulationResourceLimit as error:
                            failure={**meta,'status':'simulation_resource_failure','error':str(error),'seconds':perf_counter()-tick,
                                     'resampled_or_truncated':False}
                            (output/(dataset_id+'-failure.json')).write_text(json.dumps(failure,indent=2))
                            dataset_records.append(failure)
                            for variant in variants:
                                for solver in plan['solvers']:
                                    row={**meta,'variant':variant['id'],'solver':solver,'method':variant['id']+'::'+solver,
                                         'status':'simulation_resource_failure','spectral_gap':None,'absolute_error':None,
                                         'seconds':0.,'statistic_seconds':0.,'failure_receipt':dataset_id+'-failure.json'}
                                    rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
                            continue
                        simulation_seconds=perf_counter()-tick;path=output/(dataset_id+'.npz');np.savez_compressed(path,**arrays)
                        snapshot=load_observations(path)
                        evaluate(snapshot,meta,variants,stream)
                        dataset_records.append({**meta,**diagnostic,'simulation_seconds':simulation_seconds,'generation_repeated':False})
    if len(rows)!=plan['planned_new_attempts'] or len(dataset_records)!=plan['planned_datasets']:
        raise ValueError('Every planned denominator required')
    (output/'datasets.json').write_text(json.dumps(dataset_records,indent=2,allow_nan=False))
    grouped=defaultdict(list)
    for row in rows:grouped[(row['stage'],row['case'],row['size_law'],row['clones'],row['method'])].append(row)
    groups=[]
    for (stage,case,law,n,method),group in grouped.items():
        errors=[r['absolute_error'] for r in group if r['absolute_error'] is not None]
        groups.append({'stage':stage,'case':case,'size_law':law,'clones':n,'method':method,'attempts':len(group),
            'statuses':dict(Counter(r['status'] for r in group)),'numeric_successes':sum(r['spectral_gap'] is not None for r in group),
            'scored_successes':len(errors),'mean_absolute_error_valid_only':float(np.mean(errors)) if errors else None,
            'errors_valid_only':errors,'median_fit_seconds_all_attempts':float(np.median([r['seconds'] for r in group])),
            'median_statistic_seconds_all_attempts':float(np.median([r['statistic_seconds'] for r in group]))})
    summary={'datasets':len(dataset_records),'attempts':len(rows),'groups':groups,
        'stage_attempts':dict(Counter(r['stage'] for r in rows)),
        'dataset_resource_failures':sum(d.get('status')=='simulation_resource_failure' for d in dataset_records),
        'prior_raw_rows_preserved':len(raw_rows),'prior_temporal_rows_preserved':len(old_rows),'prior_temporal_readouts_preserved':600,
        'primary_variant':plan['primary_variant'],'offset_selected_by_truth':False,
        'confidence_established':False,'biological_validation':False,'method_novelty_established':False}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    completed={**record,'complete':True,'seconds':perf_counter()-started,'datasets':len(dataset_records),'attempts':len(rows),
        'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'attempts':len(rows),'seconds':completed['seconds']}),flush=True)


if __name__=='__main__':main()
