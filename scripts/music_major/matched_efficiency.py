"""Four primary methods measured alternately within one exclusive allocation."""
import argparse,json,os,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','author','rscript','r-library','output','prepared','main-fit','source-cache','music-roster']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('SLURM_CPUS_PER_TASK','0'))!=12:p.error('Matched12CPU exclusive Slurm required')
    import numpy as np
    from emfm.evaluation.music2_baseline.study import digest,write,seal,find_original,validate_parent
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.efficiency.telemetry import measure_process
    from emfm.evaluation.paired_analysis.io import canonical_folds,original_main
    code=Path(__file__).resolve().parents[2];plan=json.loads((code/'configs/deconvolution-paired-analysis-v1.json').read_text())
    spec=plan['parents']['input-bundle'];index,_=validated_bundle(a.input,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
    parents={};storage=a.input.parents[2]
    for name in ['main-biology','main-cellbench','main-gse220605']:
        spec=plan['parents'][name];folder=find_original(storage,spec['category'],spec['manifest_sha256'])
        validate_parent(folder,spec['manifest_sha256']);parents[name]=folder
    canonical=canonical_folds(a.input,index,plan['expected_folds']);main=original_main(parents,canonical)
    roster=json.loads(a.music_roster.read_text());a.output.mkdir(parents=True,exist_ok=False)
    validate_parent(a.prepared,digest(a.prepared/'completed.json'))
    preflight=a.output/'preflight.json'
    write(preflight,{'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
        'input_manifest_sha256':digest(a.input/'completed.json'),'all_original_inputs_prevalidated':True})
    rows=[];summaries=[];methods=['GPGA','DSSC','music','music2-t']
    for dataset in ['kang','baron','cellbench','gse220605']:
        item=next(r for r in index if r['dataset']==dataset);parent=parents['main-biology' if dataset in ['kang','baron'] else 'main-'+dataset]
        validate_parent(a.main_fit/item['directory'],digest(a.main_fit/item['directory']/'completed.json'))
        expected={'GPGA':main[dataset,item['fold']]['prediction']}
        with np.load(a.main_fit/item['directory']/'paper-pcc-init0-predictions.npz',allow_pickle=False) as z:expected['DSSC']=z['calibrated_full-rna']
        for method in ['music','music2-t']:
            r=next(r for r in roster if r['kind']=='main' and r['method']==method and r['dataset']==dataset and r['seed']==20261214)
            validate_parent(Path(r['output']),digest(Path(r['output'])/'completed.json'))
            with np.load(Path(r['output'])/(item['directory']+'-predictions.npz'),allow_pickle=False) as z:expected[method]=z['prediction']
        for mode,repeats in [('cold',range(3)),('warm',range(1))]:
            for repeat in repeats:
                order=methods[repeat:]+methods[:repeat]
                for method in order:
                    name=item['directory']+'-'+method+'-'+mode+'-'+str(repeat);out=a.output/name
                    if method in ['GPGA','DSSC']:
                        argv=[sys.executable,str(code/'scripts/dssc_major/efficiency_worker.py'),'--input',str(a.input),
                            '--main-parent',str(parent),'--main-fit',str(a.main_fit),'--prepared',str(a.prepared),
                            '--source-cache',str(a.source_cache),'--rscript',str(a.rscript),'--output',str(out),
                            '--case',item['directory'],'--method',method,'--mode','cold-full' if mode=='cold' else 'fixed-query',
                            '--search-mode','certified-pcc']
                    else:
                        argv=[sys.executable,str(code/'scripts/music_major/efficiency_worker.py'),'--input',str(a.input),'--author',str(a.author),
                            '--rscript',str(a.rscript),'--r-library',str(a.r_library),'--output',str(out),'--preflight',str(preflight),
                            '--case',item['directory'],'--method',method,'--mode',mode]
                    result=measure_process(argv,stdout=a.output/(name+'.stdout'),stderr=a.output/(name+'.stderr'),timeout=21600)
                    row={'dataset':dataset,'method':method,'mode':mode,'repeat':repeat,**result}
                    if result['complete']:
                        if method in ['GPGA','DSSC']:
                            timing=json.loads((out/'timing.json').read_text())
                            with np.load(out/'predictions.npz',allow_pickle=False) as z:prediction=z['prediction']
                        else:
                            timing=json.loads((out/'timings.json').read_text())
                            with np.load(out/'outputs.npz',allow_pickle=False) as z:prediction=z['cold_query_prediction' if mode=='cold' else 'warm_query_5_prediction']
                        np.testing.assert_allclose(prediction,expected[method],atol=1e-7,rtol=0)
                        row['detail']=timing;row['original_prediction_replayed']=True
                    rows.append(row);write(a.output/'measurements.json',rows)
                    print('MATCHED_FOUR_METHODS',dataset,method,mode,repeat,result['complete'],flush=True)
    for dataset in ['kang','baron','cellbench','gse220605']:
        for method in methods:
            cold=[r for r in rows if r['dataset']==dataset and r['method']==method and r['mode']=='cold']
            warm=next(r for r in rows if r['dataset']==dataset and r['method']==method and r['mode']=='warm')
            cs=[r['wall_seconds_including_process_startup'] for r in cold if r['complete']]
            stages=warm.get('detail',{}).get('stages',[]);ws=[]
            for i in range(1,6):
                selected=[r for r in stages if r['stage'] in ['warm_query_'+str(i),'warm_query_'+str(i)+'_calibration']]
                if selected:ws.append(sum(r['wall_seconds'] for r in selected))
            summaries.append({'dataset':dataset,'method':method,'cold_successes':len(cs),'warm_successes':len(ws),
                'cold_mean_seconds':float(np.mean(cs)) if len(cs)==3 else None,'cold_sd_seconds':float(np.std(cs,ddof=1)) if len(cs)==3 else None,
                'warm_mean_seconds':float(np.mean(ws)) if len(ws)==5 else None,'warm_sd_seconds':float(np.std(ws,ddof=1)) if len(ws)==5 else None,
                'cold_peak_RSS_MiB':max(r['sampled_process_tree_peak_RSS_bytes'] or 0 for r in cold)/2**20,
                'complete_original_prediction_replay':all(r.get('original_prediction_replayed',False) for r in [*cold,warm])})
    write(a.output/'summary.json',summaries)
    seal(a.output,{'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'kind':'matched-efficiency',
        'cpus':12,'memory_GiB':48,'exclusive_allocation':True,'BLAS_threads':1,'cold_repeats':3,'warm_repeats':5,
        'same_allocation_rotating_method_order':True,'cold_includes_fresh_Python_startup':True,'warm_includes_native_R_startup':True})


if __name__=='__main__':main()
