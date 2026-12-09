import hashlib,json
from pathlib import Path
from time import perf_counter
from subprocess import TimeoutExpired
import numpy as np
from scipy import sparse
from emfm.models.count_mixture import rna_fractions_from_read_weights
from emfm.models.deconvolution_baselines import source_yield_calibration,fraction_mse
from emfm.data.independent_task import logratio_source_yields


def calibrated_prediction(dataset,raw,calibration_labels,calibration_groups):
    nc=len(calibration_labels);q=np.asarray(raw,float)
    if nc==0:return q,None
    if dataset=='cellbench':gain=source_yield_calibration(q[:nc],calibration_labels,1e-8)
    elif dataset=='gse220605':gain=logratio_source_yields(q[:nc],calibration_labels,calibration_groups,1e-8)
    else:raise ValueError('Original biological pools must not receive additional calibration labels')
    return rna_fractions_from_read_weights(q[nc:],gain['relative_source_yields']),gain


def summarize(rows,expected,method):
    answer=[]
    for dataset,n in expected.items():
        selected=[r for r in rows if r['dataset']==dataset]
        if len(selected)!=n:raise ValueError('Every original fold, including failed folds, required')
        good=[r for r in selected if r['qualified']]
        answer.append({'dataset':dataset,'method':method,'folds':n,'qualified_folds':len(good),
                       'RMSE':float(np.sqrt(np.mean([r['MSE'] for r in good]))) if len(good)==n else None})
    return answer


def run(directory,index,provider,output,selected_datasets,*,save_error_tracebacks=False):
    if type(save_error_tracebacks) is not bool:raise ValueError('Explicit Boolean exception-trace option required')
    started=perf_counter();cache={};rows=[];unique_calls=0;fit_seconds=0.
    for item in index:
        dataset=item['dataset']
        if dataset not in selected_datasets:continue
        folder=Path(directory)/item['directory'];nc=item['calibration_rows'];record={'dataset':dataset,'fold':item['fold'],'method':provider.method}
        try:
            with np.load(folder/'input.npz',allow_pickle=False) as z:
                x=z['queries'];profile=z['pooled_profile'];labels=z['calibration_labels'];types=z['source_types'];source_groups=z['source_groups'];gene_ids=z['gene_ids']
            source=sparse.load_npz(folder/'source-counts.npz');keys=[];missing=[]
            signature_key=hashlib.sha256(profile.tobytes()).hexdigest()
            if getattr(provider,'batch_dependent',False):
                signature_key=item['directory']+'|'+signature_key
            if provider.method in ['epic-variance','dwls-mean-cpm']:
                signature_key=hashlib.sha256(source.data.tobytes()+source.indices.tobytes()+source.indptr.tobytes()+types.tobytes()).hexdigest()
            for i,(sample,y) in enumerate(zip(item['query_ids'],x)):
                key=(dataset,signature_key,sample,hashlib.sha256(y.tobytes()).hexdigest());keys.append(key)
                if key not in cache:missing.append(i)
            if missing:
                seed=int.from_bytes(hashlib.sha256((str(provider.seed)+'|'+dataset+'|'+item['fold']).encode()).digest()[:4],'big')
                metadata={**item,'source_groups':source_groups,'gene_ids':gene_ids}
                if getattr(provider,'batch_dependent',False):
                    q,eligible,detail,seconds=provider.infer(x[missing],profile,source,types,seed,metadata)
                else:q,eligible,detail,seconds=provider.infer(x[missing],profile,source,types,seed)
                unique_calls+=len(missing);fit_seconds+=seconds
                for j,i in enumerate(missing):cache[keys[i]]=(q[j],bool(eligible[j]))
                (output/(item['directory']+'-author.json')).write_text(json.dumps(detail,default=lambda a:a.tolist() if hasattr(a,'tolist') else str(a),indent=2))
            raw=np.stack([cache[key][0] for key in keys]);complete=all(cache[key][1] for key in keys)
            # Native calibration composition is permitted training information.
            # Canonical labels recover composition-balanced grouping without
            # assigning every technical replicate its own composition.
            cal_groups=[json.dumps(row.tolist(),separators=(',',':')) for row in labels]
            prediction,gain=calibrated_prediction(dataset,raw,labels,cal_groups)
            with np.load(folder/'evaluation.npz',allow_pickle=False) as z:truth,groups=z['truth'],z['groups']
            mse=fraction_mse(prediction,truth,groups) if complete else None
            record.update(qualified=complete,MSE=mse,source_unit=item['source_unit'],target=item['target'],
                          native_uncalibrated_MSE=fraction_mse(raw[nc:],truth,groups) if complete else None)
            np.savez_compressed(output/(item['directory']+'-predictions.npz'),prediction=prediction,raw=raw,truth=truth,ids=np.asarray(item['query_ids'][nc:]))
            (output/(item['directory']+'-calibration.json')).write_text(json.dumps(gain,default=lambda a:a.tolist() if hasattr(a,'tolist') else a,indent=2))
        except (ValueError,RuntimeError,FloatingPointError,TimeoutExpired,np.linalg.LinAlgError,OSError) as exc:
            record.update(qualified=False,MSE=None,error=type(exc).__name__+': '+str(exc))
            if save_error_tracebacks:
                import traceback
                name=item['directory']+'-error.txt';(output/name).write_text(traceback.format_exc(),encoding='utf-8')
                record['error_traceback_file']=name
            if hasattr(exc,'author_detail'):
                (output/(item['directory']+'-author.json')).write_text(json.dumps(exc.author_detail,default=str,indent=2))
        rows.append(record)
        (output/'progress.json').write_text(json.dumps({'method':provider.method,'folds_completed':len(rows),'qualified_folds':sum(r['qualified'] for r in rows)}))
        (output/'folds.json').write_text(json.dumps(rows,indent=2))
        print(json.dumps({'method':provider.method,'dataset':dataset,'fold':item['fold'],'qualified':record['qualified']}),flush=True)
    expected={d:{'kang':16,'baron':4,'cellbench':8,'gse220605':6}[d] for d in selected_datasets}
    summary={'method':provider.method,'metrics':summarize(rows,expected,provider.method),'unique_author_query_fits':unique_calls,
             'fit_seconds_including_author_processes':fit_seconds,'wall_seconds':perf_counter()-started,'no_new_benchmark':True}
    (output/'summary.json').write_text(json.dumps(summary,indent=2));return summary
