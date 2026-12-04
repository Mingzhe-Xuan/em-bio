"""Compare unmodified author EMixed RNA core under the original full task roles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['cellbench','gse220605'],required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--archive-directory',type=Path,default=Path('cache/foundation-source-archives'))
    p.add_argument('--source-manifest',type=Path,default=Path('configs/emixed-source-v1.json'))
    p.add_argument('--rscript',type=Path,required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real author EMixed comparison requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.original_mixture_tasks import original_mixture_tasks
    from emfm.data.independent_task import generic_reference_profiles,logratio_source_yields
    from emfm.models.author_emixed import verified_emixed_core,author_emixed_rna
    from emfm.models.count_mixture import fit_count_mixture,rna_fractions_from_read_weights
    from emfm.models.deconvolution_baselines import source_yield_calibration,fraction_mse
    started=perf_counter();_,source=verified_emixed_core(args.archive_directory,args.source_manifest)
    tasks,parent,path,metadata=original_mixture_tasks(args.dataset)
    output=Path('runs/author-emixed')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'dataset':args.dataset,
        'parent_protocol_sha256':sha256_file(path),'source_manifest_sha256':sha256_file(args.source_manifest),
        'author_source':source,'target':metadata['target'],'rscript':str(args.rscript),
        'source_config':metadata['source'],
        'scope':'Unmodified author RNA-only core with exact supplied count signature; same-information external paper yield correction. Neutral DNAm compatibility arrays are not measured data. Not full package/QN/paper replication; not a new method.'}
    (output/'config.json').write_text(json.dumps(config,indent=2));cache={};metrics=[];native_runs=[]
    serialize=lambda value:value.tolist() if hasattr(value,'tolist') else value
    for task in tasks:
        folder=output/task['fold'];folder.mkdir();x=task['counts'];labels=task['labels'];k=labels.shape[1]
        references=task['reference']
        phi=generic_reference_profiles(x[references].toarray(),np.arange(len(references)),task['pure'][references],k,metadata['pseudocount'])
        profile_key=task['source']+':'+hashlib.sha256(phi.tobytes()).hexdigest()
        rows=np.concatenate([task['calibration'],task['evaluation']]);keys=[];missing=[]
        for row in rows:
            values=x[row].toarray().ravel()
            key=(profile_key,str(task['ids'][row]),hashlib.sha256(values.tobytes()).hexdigest());keys.append(key)
            if key not in cache:missing.append((key,values))
        if missing:
            values=np.stack([values for _,values in missing]);native=author_emixed_rna(values,phi,args.archive_directory,args.rscript,args.source_manifest)
            for i,(key,counts) in enumerate(missing):
                same=fit_count_mixture(counts,phi,solver='squarem',max_iter=metadata['count_settings']['max_iter'],tol=metadata['count_settings']['tolerance'])
                if not same['converged']:raise ValueError('Converged same-likelihood strong control required')
                cache[key]=(native['native_read_fractions'][i],same['weights'])
            native_runs.append({key:value for key,value in native.items() if key not in ('native_read_fractions','paper_cell_size_corrected_fractions')})
        all_weights=[np.stack([cache[key][position] for key in keys]) for position in (0,1)]
        predictions={};gains={};nc=len(task['calibration'])
        for name,weights in zip(('emixed-author-native','same-likelihood-converged'),all_weights):
            gain=(source_yield_calibration(weights[:nc],labels[task['calibration']],metadata['floor']) if args.dataset=='cellbench' else
                  logratio_source_yields(weights[:nc],labels[task['calibration']],task['groups'][task['calibration']],metadata['floor']))
            predictions[name+'_read']=weights[nc:]
            predictions[name+'_matched-calibration']=rna_fractions_from_read_weights(weights[nc:],gain['relative_source_yields'])
            gains[name]=gain
        np.savez_compressed(folder/'predictions.npz',**predictions,nominal_fractions=labels[task['evaluation']],cell_ids=task['ids'][task['evaluation']])
        (folder/'calibration.json').write_text(json.dumps(gains,default=serialize,indent=2))
        (folder/'split.json').write_text(json.dumps({role:task['ids'][task[role]].tolist() for role in ('reference','calibration','evaluation')},indent=2))
        for name,prediction in predictions.items():
            mse=fraction_mse(prediction,labels[task['evaluation']],task['groups'][task['evaluation']])
            metrics.append({'fold':task['fold'],'model':name,'nominal_fraction_macro_mse':mse,
                'nominal_fraction_macro_rmse':float(np.sqrt(mse)),'target':metadata['target'],'scope':config['scope']})
        print('author_emixed_fold_complete='+task['fold'],flush=True)
    (output/'native-r-runs.json').write_text(json.dumps(native_runs,default=serialize,indent=2))
    with (output/'metrics.jsonl').open('w') as f:
        for row in metrics:f.write(json.dumps(row)+'\n')
    artifacts={p.relative_to(output).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.rglob('*') if p.is_file() and p.name!='config.json'}
    done={**config,'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'eligible_folds':len(tasks),
          'unique_raw_author_fits':len(cache),'native_process_calls':len(native_runs),'seconds':perf_counter()-started}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
