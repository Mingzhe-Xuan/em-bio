"""Slurm-only paired global-barcode bootstrap of frozen real count predictions."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/lineage-count-uncertainty-v1.json'))
    parser.add_argument('--inputs',type=Path,required=True);parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--run-id',required=True);parser.add_argument('--expected-source',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual count uncertainty requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import numpy as np
    from emfm.evaluation.lineage_count_uncertainty import paired_delta,cluster_counts,ClusterResampler,aggregate,interval
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started=perf_counter();plan=json.loads(args.plan.read_text(encoding='utf-8'))
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'lineage-count-uncertainty',args.run_id,
        estimated_output_bytes=32*1024**2,scratch_bytes=128*1024**2)
    if args.inputs.is_symlink() or not args.inputs.resolve().is_relative_to(args.storage_root.resolve()/'runs/lineage-observed-study'):
        raise ValueError('Owned exact frozen observed-study input required')
    manifest=args.inputs/'completed.json'
    if sha256_file(manifest)!=plan['input_manifest_sha256']:raise ValueError('Pinned adopted input manifest required')
    complete=json.loads(manifest.read_text())
    if not complete['complete'] or complete['source_commit']!=plan['expected_input_source'] or complete['protocol_sha256']!=plan['expected_input_protocol_sha256']:
        raise ValueError('Exact frozen source and prediction protocol required')
    for name,info in complete['artifacts'].items():
        if Path(name).name!=name:raise ValueError('Literal input artifact names required')
        path=args.inputs/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=info['size'] or sha256_file(path)!=info['sha256']:
            raise ValueError('Full frozen input artifact size/SHA mismatch')
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
        'protocol_sha256':sha256_file(args.plan),'storage':storage,'numpy_version':version('numpy'),
        'predictors_refitted':False,'model_selection_repeated':False,'foundation_model_comparison':False}
    (output/'config.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    rows=[json.loads(line) for line in (args.inputs/'selected-test.jsonl').read_text().splitlines()]
    if len(rows)!=576 or any(not row['fit_valid'] or row['status']!='ok_prediction' or row['role']!='test' for row in rows):
        raise ValueError('All576 predeclared valid held-out paired prediction groups required')
    index={(r['task_id'],r['method'],r['keep_probability'],r['replicate']):r for r in rows}
    pairs=[];clusters=[]
    for task in plan['task_ids']:
        with np.load(args.inputs/(task+'-predictions.npz'),allow_pickle=False) as arrays:
            for keep in plan['keep_probabilities']:
                for replicate in range(1 if keep==1 else plan['mask_replicates']):
                    for first,second in plan['comparisons']:
                        source=[]
                        for method in (first,second):
                            row=index[task,method,keep,replicate];key=row['point_key']
                            values={name:np.asarray(arrays[key+'_'+name]).copy() for name in ('clone_columns','late','log_probability')}
                            if not np.isclose(-values['log_probability'].mean(),row['nll'],rtol=0,atol=1e-12):raise ValueError('Frozen group NLL and saved point predictions must agree')
                            source.append(values)
                        ids,delta=paired_delta(*source);clusters.append(ids)
                        pairs.append({'task_id':task,'keep_probability':keep,'replicate':replicate,'first':first,'second':second,
                            'ids':ids,'delta':delta,'point_delta':float(delta.mean())})
    ids=np.unique(np.concatenate(clusters));counts=cluster_counts(ids,plan['replicates'],plan['seed'])
    resampler=ClusterResampler(ids,counts);level_draws={};level_points={};results=[];saved={}
    for comparison,(first,second) in enumerate(plan['comparisons']):
        for task in plan['task_ids']:
            for keep in plan['keep_probabilities']:
                values=[p for p in pairs if (p['task_id'],p['keep_probability'],p['first'],p['second'])==(task,keep,first,second)]
                expected=1 if keep==1 else plan['mask_replicates']
                if len(values)!=expected:raise ValueError('Every predeclared paired technical mask required')
                vector=aggregate([resampler.group(p['ids'],p['delta']) for p in values]);point=float(np.mean([p['point_delta'] for p in values]))
                key=(comparison,task,keep);level_draws[key]=vector;level_points[key]=point
                name='level_'+str(len(results));saved[name]=vector
                results.append({'scope':'task_level','first':first,'second':second,'task_id':task,'keep_probability':keep,
                    'n_per_group':[len(p['ids']) for p in values],'draw_key':name,**interval(vector,point)})
        for keep in plan['keep_probabilities']:
            vector=aggregate([level_draws[comparison,task,keep] for task in plan['task_ids']])
            point=float(np.mean([level_points[comparison,task,keep] for task in plan['task_ids']]))
            name='retention_'+str(len(results));saved[name]=vector
            results.append({'scope':'domain_macro_retention','first':first,'second':second,'keep_probability':keep,
                'draw_key':name,**interval(vector,point)})
        for label,retentions in [('masked_macro',plan['keep_probabilities'][1:]),('all_levels_macro',plan['keep_probabilities'])]:
            keys=[(comparison,task,keep) for task in plan['task_ids'] for keep in retentions]
            vector=aggregate([level_draws[key] for key in keys]);point=float(np.mean([level_points[key] for key in keys]))
            name=label+'_'+str(comparison);saved[name]=vector
            results.append({'scope':label,'first':first,'second':second,'draw_key':name,**interval(vector,point)})
    np.savez_compressed(output/'bootstrap-draws.npz',global_barcode_ids=ids,cluster_counts=counts,**saved)
    (output/'summary.json').write_text(json.dumps({'global_test_barcode_clusters':len(ids),'replicates':plan['replicates'],
        'comparisons':len(plan['comparisons']),'paired_mask_groups':len(pairs),'results':results,
        'predictors_refitted':False,'independent_biological_cultures_verified':False},indent=2,allow_nan=False))
    complete={**record,'complete':True,'seconds':perf_counter()-started,
        'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(complete,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'seconds':complete['seconds'],'global_test_barcode_clusters':len(ids)}),flush=True)


if __name__=='__main__':main()
