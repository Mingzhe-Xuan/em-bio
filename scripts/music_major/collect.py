"""Sealed complete-task comparison; failed settings never get subset scores."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roster',type=Path,action='append',required=True)
    p.add_argument('--only-main',action='store_true',help='Independent main-task replay while longer application jobs continue')
    for name in ['input','storage-root','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Slurm evaluation required')
    import numpy as np
    from emfm.evaluation.music2_baseline.study import digest,seal,write,validate_parent,find_original
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.paired_analysis.io import canonical_folds,original_main,aligned_prediction
    from emfm.evaluation.music_major.analysis import paired_seed_losses,reference_effects
    from emfm.evaluation.dssc_major.analysis import state_summary
    from emfm.models.deconvolution_baselines import fraction_mse
    a.output.mkdir(parents=True,exist_ok=False);records=[];audit=[];parents={}
    for path in a.roster:records.extend(json.loads(path.read_text()))
    if a.only_main:records=[r for r in records if r['kind']=='main']
    if len({r['job_id'] for r in records})!=len(records):raise ValueError('Unique producer jobs required')
    for row in records:
        root=Path(row['output']);receipt=json.loads(Path('logs/job-'+row['job_id']+'-status.json').read_text())
        if receipt['source_commit']!=row['source_commit']:raise ValueError('Exact-source receipts required')
        if receipt['exit_code']:
            audit.append({**row,'producer_exit_code':receipt['exit_code'],'completed':False});continue
        manifest=validate_parent(root,digest(root/'completed.json'))
        if manifest['source_commit']!=row['source_commit'] or manifest['job_id']!=row['job_id']:raise ValueError('Producer seal mismatch')
        parents[row['job_id']]=manifest;audit.append({**row,'producer_exit_code':0,'completed':True,'manifest_sha256':digest(root/'completed.json')})
    write(a.output/'producer-audit.json',audit)
    settings=json.loads(Path('configs/deconvolution-paired-analysis-v1.json').read_text());spec=settings['parents']['input-bundle']
    index,_=validated_bundle(a.input,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
    canonical=canonical_folds(a.input,index,settings['expected_folds']);main_parents={}
    for name in ['main-biology','main-cellbench','main-gse220605']:
        spec=settings['parents'][name];root=find_original(a.storage_root,spec['category'],spec['manifest_sha256'])
        validate_parent(root,spec['manifest_sha256']);main_parents[name]=root
    primary=original_main(main_parents,canonical);tables=[];paired=[]
    for method,seeds in [('music',[20261214]),('music2-t',[20261214,20261215,20261216])]:
        predictions={s:{k:None for k in canonical} for s in seeds}
        for dataset,expected in settings['expected_folds'].items():
            seed_rows=[]
            for seed in seeds:
                r=next(r for r in records if r['kind']=='main' and r['dataset']==dataset and r['method']==method and r['seed']==seed)
                if r['job_id'] not in parents:seed_rows.append({'seed':seed,'finite_folds':0,'budget_RMSE':None,'strict_RMSE':None});continue
                root=Path(r['output']);folds=json.loads((root/'folds.json').read_text());summary=json.loads((root/'summary.json').read_text())
                if len(folds)!=expected:raise ValueError('Complete original fold denominator required')
                for fold in folds:
                    key=dataset,fold['fold'];f=canonical[key]
                    if fold['budget_valid']:
                        with np.load(root/(fold['case']+'-predictions.npz'),allow_pickle=False) as z:
                            value=aligned_prediction({'sample_ids':z['ids'],'truth':z['truth'],'prediction':z['prediction']},f)
                        mse=float(fraction_mse(value,f['truth'],f['groups']))
                        if abs(mse-fold['MSE'])>1e-12:raise ValueError('Saved macro MSE must replay')
                        predictions[seed][key]=value
                if method=='music':
                    summary['strict_RMSE']=None
                    summary['native_return_folds']=summary['author_stopped_folds']
                    summary['author_stopped_folds']=None
                    summary['stop_scope']='Native function return; no outer convergence flag. Inner diagnostics retained.'
                seed_rows.append({'seed':seed,**summary})
            values=[r['budget_RMSE'] for r in seed_rows];strict=[r['strict_RMSE'] for r in seed_rows]
            tables.append({'dataset':dataset,'method':method,'seeds':seed_rows,'expected_folds':expected,
                'budget_RMSE_mean':float(np.mean(values)) if all(v is not None for v in values) else None,
                'budget_RMSE_sd':float(np.std(values,ddof=1)) if len(values)>1 and all(v is not None for v in values) else None,
                'strict_RMSE_mean':float(np.mean(strict)) if all(v is not None for v in strict) else None})
        paired.extend({'method':method,**row} for row in paired_seed_losses(canonical,primary,[predictions[s] for s in seeds]))
    write(a.output/'main-results.json',tables);write(a.output/'paired-effects.json',paired)
    if a.only_main:
        seal(a.output,{'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
            'kind':'collection-main','producer_jobs':len(records),'successful_producer_jobs':len(parents),
            'original_folds':34,'paper_updated':False})
        return
    states=[]
    for method,seeds,designs in [('music',[20261214],['cohort']),('music2-t',[20261214,20261215,20261216],['cohort','native-conditions'])]:
        for design in designs:
            seed_rows=[]
            for seed in seeds:
                chosen=[r for r in records if r['kind']=='state' and r['method']==method and r['design']==design and r['seed']==seed]
                rows=[];donors=[r['donor'] for r in chosen];label=method+'-'+design
                if len(chosen)!=8:raise ValueError('Exact8donor original state denominator required')
                for r in chosen:
                    if r['job_id'] in parents:
                        rows.extend({**v,'method':label} for v in json.loads((Path(r['output'])/'query-results.json').read_text()))
                try:
                    curves,areas,donor_curves=state_summary(rows,donors,[label])
                    if method=='music':
                        for r in [*curves,*areas,*donor_curves]:r['native_return_queries']=r.pop('stationary_queries')
                    seed_rows.append({'seed':seed,'complete':True,'area':areas[0],'curves':curves,'donor_curves':donor_curves})
                except ValueError as exc:seed_rows.append({'seed':seed,'complete':False,'error':str(exc),'available_rows':len(rows)})
            summary={'method':method,'design':design,'seeds':seed_rows}
            for key in ['MSE_area','excess_MSE_area','L1_drift_area']:
                values=[r['area'][key] for r in seed_rows if r['complete']]
                summary[key+'_mean']=float(np.mean(values)) if len(values)==len(seeds) else None
                summary[key+'_sd']=float(np.std(values,ddof=1)) if len(values)==len(seeds) and len(seeds)>1 else None
            states.append(summary)
    write(a.output/'state-results.json',states)
    applications=[];efficiency=[];reference=[];clinical_uncertainty=[]
    for row in records:
        if row['job_id'] not in parents:continue
        root=Path(row['output'])
        if row['kind']=='clinical-analysis':
            all_settings=json.loads((root/'application-results.json').read_text())
            all_paired=json.loads((root/'paired-flow-errors.json').read_text())
            applications.append({**{k:row[k] for k in ['method','case','seed']},
                'primary':[r for r in all_settings if r['primary']],
                'paired_flow':[r for r in all_paired if r['primary']],
                'all_settings':all_settings,'all_paired_flow':all_paired})
        if row['kind']=='efficiency':
            timing=json.loads((root/'timings.json').read_text());stages=timing['stages'];mode=row['mode']
            measured=[r for r in stages if r['stage'] in (['source_input_and_provider_initialization','cold_query','cold_query_calibration'] if mode=='cold' else ['warm_query_'+str(i) for i in range(1,6)]+['warm_query_'+str(i)+'_calibration' for i in range(1,6)])]
            item=next(r for r in index if r['dataset']==row['dataset'])
            with np.load(a.input/item['directory']/'evaluation.npz',allow_pickle=False) as z:truth=z['truth'];groups=z['groups']
            labels=['cold_query'] if mode=='cold' else ['warm_query_'+str(i) for i in range(1,6)]
            with np.load(root/'outputs.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['sample_ids'],np.asarray(item['query_ids'][item['calibration_rows']:]))
                errors=[float(np.sqrt(fraction_mse(z[label+'_prediction'],truth,groups))) for label in labels]
            efficiency.append({**{k:row[k] for k in ['method','dataset','mode','repeat']},'all_calls_finite':all(r['qualified'] for r in timing['calls']),
                'seconds':float(sum(r['wall_seconds'] for r in measured)/(1 if mode=='cold' else 5)),
                'sampled_process_tree_peak_RSS_MiB':max(r['sampled_process_tree_peak_RSS_bytes'] for r in stages)/2**20,
                'first_original_fold_RMSEs':errors,'query_rows_in_native_batch':len(item['query_ids']),
                'evaluation_rows':item['evaluation_rows'],'fresh_R_startup_and_native_reference_estimation_charged':True})
        if row['kind']=='clinical-robustness':
            clinical_uncertainty.append({'method':row['method'],'seed':row['seed'],
                'blood':json.loads((root/'blood-refit-bootstrap.json').read_text()),
                'islet':json.loads((root/'islet-paired-correlations.json').read_text())})
        if row['kind']=='reference':reference.append({**row,'summary':json.loads((root/'summary.json').read_text())})
    from emfm.evaluation.reference_uncertainty.collection import read_score_rows
    refplan=json.loads(Path('configs/deconvolution-reference-uncertainty-strong-blend-v1.json').read_text())
    effects=[]
    for dataset in ['kang','baron']:
        spec=refplan['parents']['reference-'+dataset];root=find_original(a.storage_root,spec['category'],spec['manifest_sha256'])
        validate_parent(root,spec['manifest_sha256'])
        anchor=[r for r in read_score_rows(root/'anchor-query-scores.tsv') if r['method']=='shared_count4']
        deleted=[r for r in read_score_rows(root/'query-scores.tsv') if r['method']=='shared_count4']
        donors=sorted({r['donor'] for r in anchor})
        for method,seeds in [('music',[20261214]),('music2-t',[20261214,20261215,20261216])]:
            selected=[next(r for r in records if r['kind']=='reference' and r['dataset']==dataset and r['method']==method and r['seed']==seed) for seed in seeds]
            if not all(r['job_id'] in parents for r in selected):
                effects.append({'dataset':dataset,'method':method,'complete':False,'error':'Missing completed reference producer'});continue
            seed_rows=[json.loads((Path(r['output'])/'reference-results.json').read_text()) for r in selected]
            effects.append({'dataset':dataset,'method':method,**reference_effects(anchor,deleted,seed_rows,donors,method)})
    write(a.output/'clinical-results.json',applications);write(a.output/'efficiency-results.json',efficiency);write(a.output/'reference-results.json',reference)
    write(a.output/'clinical-uncertainty.json',clinical_uncertainty);write(a.output/'reference-effects.json',effects)
    seal(a.output,{'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'kind':'collection',
        'producer_jobs':len(records),'successful_producer_jobs':len(parents),'all_original_tasks_preserved':True,'paper_updated':False})


if __name__=='__main__':main()
