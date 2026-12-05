"""Slurm-only raw-pair replay of immutable three-time observations and prior controls."""
import argparse
from collections import Counter,defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/lineage-raw-pair-replay-v1.json'))
    parser.add_argument('--input-run',type=Path,required=True)
    parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual raw-pair replay requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import numpy as np
    from data import load_observed_snapshots
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.models.lineage_operator import clone_pair_matrices
    from emfm.models.lineage_raw_pairs import RawPairSettings,fit_raw_pairs
    started=perf_counter();plan=json.loads(args.plan.read_text())
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'lineage-raw-pair-replay',args.run_id,
                        estimated_output_bytes=256*1024**2,scratch_bytes=128*1024**2)
    inputs=args.input_run
    if inputs.is_symlink() or not inputs.resolve().is_relative_to(args.storage_root.resolve()/'runs/lineage-temporal-finite') or inputs.name!=plan['input_run_id']:
        raise ValueError('Exact owned temporal input run required')
    if sha256_file(inputs/'completed.json')!=plan['input_completion_sha256']:raise ValueError('Pinned input completion SHA required')
    prior=json.loads((inputs/'completed.json').read_text())
    if not prior['complete'] or prior['source_commit']!=plan['input_source_commit'] or prior['protocol_sha256']!=plan['input_protocol_sha256']:
        raise ValueError('Exact prior source/protocol required')
    for name,info in prior['artifacts'].items():
        path=inputs/name
        if Path(name).name!=name or path.is_symlink() or path.stat().st_size!=info['size'] or sha256_file(path)!=info['sha256']:
            raise ValueError('Full pinned input inventory required: '+name)
    datasets=json.loads((inputs/'datasets.json').read_text())
    baseline_bytes=(inputs/'attempts.jsonl').read_bytes()
    baseline=[json.loads(line) for line in baseline_bytes.decode().splitlines()]
    original={r['dataset_id']:r for r in baseline if r['method']=='corrected-union'}
    if len(datasets)!=plan['planned_datasets'] or len(baseline)!=plan['preserved_prior_method_rows'] or len(original)!=len(datasets):
        raise ValueError('Full original dataset and control denominators required')
    (output/'prior-baselines.jsonl').write_bytes(baseline_bytes)
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
            'protocol_sha256':sha256_file(args.plan),'storage':storage,'input_run':str(inputs),
            'input_completion_sha256':plan['input_completion_sha256'],
            'versions':{p:version(p) for p in ('numpy','scipy')},'only_observed_arrays_loaded':True,
            'dataset_generation_repeated':False,'biological_accuracy_established':False}
    (output/'config.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    (output/'input-receipt.json').write_text(json.dumps({'source_commit':prior['source_commit'],
        'completed_sha256':plan['input_completion_sha256'],'artifacts':prior['artifacts']},indent=2))
    lags=[prior['protocol']['intervals'][0],sum(prior['protocol']['intervals'])];rows=[]
    with (output/'attempts.jsonl').open('w') as stream:
        for item in datasets:
            dataset_id=item['dataset_id'];reference=original[dataset_id]
            snapshots=load_observed_snapshots(inputs/(dataset_id+'.npz'))
            pairs=[clone_pair_matrices(snapshots[0],snapshots[i]) for i in (1,2)]
            G=pairs[0]['G'];H=np.array([p['H'] for p in pairs])
            for i,pair in enumerate(pairs):
                if not np.array_equal(pair['G'],reference['operator_pairs'][i]['G']) or not np.array_equal(pair['H'],reference['operator_pairs'][i]['H']):
                    raise ValueError('Replay must use exactly the same observed pair tables')
            full_fits={}
            for method in plan['methods']:
                settings=RawPairSettings(**{**plan['common_settings'],**method['settings']})
                tick=perf_counter();fit=fit_raw_pairs(G,H,lags,optimizer=method['optimizer'],settings=settings)
                seconds=perf_counter()-tick;full_fits[method['id']]=fit
                compact={k:v for k,v in fit.items() if k!='starts'}
                compact['starts']=[{k:v for k,v in start.items() if k!='trace'} for start in fit['starts']]
                valid=reference['constant_bidirectional_model_valid'] and reference['truth_gap'] is not None
                row={'dataset_id':dataset_id,'case':reference['case'],'clones':reference['clones'],
                     'replicate':reference['replicate'],'seed':reference['seed'],'method':method['id'],
                     'truth_gap':reference['truth_gap'],'valid_model_scope':bool(valid),
                     'seconds':seconds,'absolute_error':abs(fit['spectral_gap']-reference['truth_gap'])
                        if fit['spectral_gap'] is not None and valid else None,
                     'full_trace_artifact':dataset_id+'-fits.json',**compact}
                rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                print(json.dumps({'dataset':dataset_id,'method':method['id'],'status':fit['status'],'seconds':seconds}),flush=True)
            (output/(dataset_id+'-fits.json')).write_text(json.dumps(full_fits,allow_nan=False))
    grouped=defaultdict(list)
    for row in rows:grouped[(row['case'],row['clones'],row['method'])].append(row)
    groups=[]
    for (case,clones,method),group in grouped.items():
        errors=[r['absolute_error'] for r in group if r['absolute_error'] is not None]
        groups.append({'case':case,'clones':clones,'method':method,'attempts':len(group),
            'statuses':dict(Counter(r['status'] for r in group)),
            'numeric_successes':sum(r['spectral_gap'] is not None for r in group),'scored_successes':len(errors),
            'mean_absolute_error_valid_only':float(np.mean(errors)) if errors else None,'errors_valid_only':errors,
            'median_seconds_all_attempts':float(np.median([r['seconds'] for r in group]))})
    paired=[]
    for item in datasets:
        records={r['method']:r for r in rows if r['dataset_id']==item['dataset_id']}
        a,b=records['raw-joint-GEM'],records['raw-joint-direct']
        if a['spectral_gap'] is not None and b['spectral_gap'] is not None:
            paired.append({'dataset_id':item['dataset_id'],'case':a['case'],'clones':a['clones'],
                'valid_model_scope':a['valid_model_scope'],'GEM_error':a['absolute_error'],'direct_error':b['absolute_error'],
                'objective_difference_GEM_minus_direct':a['best_candidate']['normalized_negative_working_objective']-
                    b['best_candidate']['normalized_negative_working_objective'],
                'gap_difference':a['spectral_gap']-b['spectral_gap'],'seconds_GEM':a['seconds'],'seconds_direct':b['seconds']})
    summary={'datasets':len(datasets),'attempts':len(rows),'groups':groups,'paired_numeric_successes':paired,
             'prior_method_rows_preserved':len(baseline),'prior_readout_attempts_preserved':600,
             'confidence_established':False,'method_novelty_established':False,'true_count_likelihood':False,
             'actual_biological_validation':False}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    completed={**record,'complete':True,'seconds':perf_counter()-started,'attempts':len(rows),'datasets':len(datasets),
        'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(completed,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'attempts':len(rows),'seconds':completed['seconds']}),flush=True)


if __name__=='__main__':main()
