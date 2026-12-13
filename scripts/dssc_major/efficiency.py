"""Matched fresh processes, full tuning and fixed-query inference reported apart."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','layout','main-fit','prepared','source-cache','rscript','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--layout-sha256',required=True)
    p.add_argument('--search-mode',choices=['full','certified-pcc'],default='full')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Real matched efficiency requires immutable Slurm execution')
    if int(os.environ.get('SLURM_CPUS_PER_TASK','0'))!=12:raise ValueError('Same declared 12-CPU allocation required')
    import numpy as np
    from emfm.evaluation.external_baselines.io import validated_bundle,validated_method_run
    from emfm.evaluation.efficiency.telemetry import measure_process
    from emfm.evaluation.paired_analysis.io import canonical_folds,original_main
    from run import digest,write,seal,validate
    code=Path(__file__).resolve().parents[2]
    plan=json.loads((code/'configs/deconvolution-paired-strong-neighbors-v1.json').read_text())
    if digest(a.layout)!=a.layout_sha256:raise ValueError('Frozen original producer layout required')
    layout=json.loads(a.layout.read_text());parents={}
    for name in ['main-biology','main-cellbench','main-gse220605']:
        spec=plan['parents'][name];folder=Path(layout[name]['directory'])
        validated_method_run(folder,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
        parents[name]=folder
    spec=plan['parents']['input-bundle']
    index,_=validated_bundle(a.input,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
    canonical=canonical_folds(a.input,index,plan['expected_folds']);main=original_main(parents,canonical)
    validate(a.prepared)
    a.output.mkdir(parents=True,exist_ok=False);rows=[];summaries=[]
    cases=[next(r for r in index if r['dataset']==dataset) for dataset in ['kang','baron','cellbench','gse220605']]
    worker=code/'scripts/dssc_major/efficiency_worker.py'
    for item in cases:
        parent=parents['main-biology' if item['dataset'] in ['kang','baron'] else 'main-'+item['dataset']]
        validate(a.main_fit/item['directory'])
        for mode,count in [('cold-full',3),('fixed-query',1)]:
            for repeat in range(count):
                # Alternate order without selecting cases or timing outcomes.
                methods=['GPGA','DSSC'] if repeat%2==0 else ['DSSC','GPGA']
                for method in methods:
                    stem=item['directory']+'-'+mode+'-'+method+'-'+str(repeat)
                    out=a.output/stem
                    argv=[sys.executable,str(worker),'--input',str(a.input),'--main-parent',str(parent),
                        '--main-fit',str(a.main_fit),'--prepared',str(a.prepared),'--source-cache',str(a.source_cache),
                        '--rscript',str(a.rscript),'--output',str(out),'--case',item['directory'],'--method',method,'--mode',mode,
                        '--search-mode',a.search_mode]
                    measurement=measure_process(argv,stdout=a.output/(stem+'.stdout'),stderr=a.output/(stem+'.stderr'),timeout=21600)
                    row={'case':item['directory'],'dataset':item['dataset'],'method':method,'mode':mode,'repeat':repeat,**measurement}
                    if measurement['complete']:
                        detail=json.loads((out/'timing.json').read_text());row['detail']=detail
                        with np.load(out/'predictions.npz',allow_pickle=False) as z:q=z['prediction']
                        if method=='GPGA':expected=main[item['dataset'],item['fold']]['prediction']
                        else:
                            with np.load(a.main_fit/item['directory']/'paper-pcc-init0-predictions.npz',allow_pickle=False) as z:
                                expected=z['calibrated_full-rna']
                        np.testing.assert_allclose(q,expected,atol=1e-7,rtol=0)
                        row['original_predictions_replayed']=True
                        row['all_stationary']=all(c['stationary'] for c in detail['calls'])
                    rows.append(row);write(a.output/'measurements.json',rows)
                    print('MATCHED_EFFICIENCY',stem,measurement['complete'],measurement['wall_seconds_including_process_startup'],flush=True)
    for item in cases:
        for method in ['GPGA','DSSC']:
            cold=[r for r in rows if r['case']==item['directory'] and r['method']==method and r['mode']=='cold-full']
            warm=next(r for r in rows if r['case']==item['directory'] and r['method']==method and r['mode']=='fixed-query')
            times=[r['wall_seconds_including_process_startup'] for r in cold if r['complete']]
            hot=[s['wall_seconds'] for s in warm.get('detail',{}).get('stages',[]) if s['stage'].startswith('warm_query_')]
            summaries.append({'case':item['directory'],'dataset':item['dataset'],'method':method,'search_mode':a.search_mode,
                'cold_successes':len(times),'cold_attempts':3,
                'cold_mean_seconds':float(np.mean(times)) if len(times)==3 else None,
                'cold_sd_seconds':float(np.std(times,ddof=1)) if len(times)==3 else None,
                'cold_peak_process_tree_RSS_bytes':max(r['sampled_process_tree_peak_RSS_bytes'] or 0 for r in cold),
                'conditional_fits':len(hot),'conditional_query_mean_seconds':float(np.mean(hot)) if len(hot)==5 else None,
                'conditional_query_sd_seconds':float(np.std(hot,ddof=1)) if len(hot)==5 else None,
                'original_batch_rows':len(item['query_ids']),'original_gene_panel':item['genes'],
                'cold_stationary_repetitions':sum(r.get('all_stationary',False) for r in cold),
                'cold_native_cv_fits':[r.get('detail',{}).get('cv_budget',{}).get('native_cv_fits')
                    if r.get('detail',{}).get('cv_budget') else None for r in cold],
                'DSSC_CV_in_cold_only':True,'inference_work_recomputed':True})
    write(a.output/'summary.json',summaries)
    seal(a.output,{'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'search_mode':a.search_mode,
        'layout_sha256':a.layout_sha256,'CPUs':12,'BLAS_threads':1,'cold_repeats':3,'conditional_repeats':5,
        'source_learning_and_query_CV_charged_in_cold':True,'answer_cache_used':False,'paper_updated':False})


if __name__=='__main__':main()
