"""Evaluate the fixed author's Python DWLS on the original real mixture tasks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
    p.add_argument('--dataset',choices=('cellbench','gse220605'),required=True)
    p.add_argument('--protocol',type=Path,default=Path('configs/author-dwls-control-v1.json'))
    p.add_argument('--archive-directory',type=Path,default=Path('cache/foundation-source-archives'))
    p.add_argument('--representation-cache',type=Path);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real author DWLS evaluation requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    import numpy as np
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.models.author_dwls import load_author_dwls,pure_cpm_signatures
    from emfm.models.deconvolution_baselines import fraction_mse,source_yield_calibration
    from emfm.models.count_mixture import rna_fractions_from_read_weights
    from emfm.data.independent_task import logratio_source_yields
    started=perf_counter();plan=json.loads(args.protocol.read_text());solver,author=load_author_dwls(args.archive_directory,plan['source_manifest'])
    tasks=[];support=None
    if args.dataset=='cellbench':
        from emfm.data.cellbench_task import load_cellbench_cache,split_cellbench_records
        from emfm.data.cellbench_embedding import load_representation_cache,aggregate_visible_counts
        parent_path=Path('configs/cellbench-counts-pilot-v1.json');parent=json.loads(parent_path.read_text())
        data,_,_=load_cellbench_cache(parent['cache_directory'],parent['cache_config_sha256'])
        if args.representation_cache:
            ids=[tech+':'+r['cell_id'] for tech in parent['platforms'] for r in data[tech]['records']]
            _,vocab,_,rep=load_representation_cache(args.representation_cache,sha256_file(parent_path),ids)
            for tech in data:data[tech]['counts']=aggregate_visible_counts(data[tech]['counts'],data[tech]['gene_ids'],vocab[tech]);data[tech]['gene_ids']=vocab[tech]['symbols']
            support={'config_sha256':rep['config_sha256'],'scope':'Exact native vocabulary before final token selection'}
        for tech in parent['platforms']:
            item=data[tech]
            for amount in parent['held_amounts_pg']:
                f=split_cellbench_records(item['records'],item['fractions'],amount,parent['split'])
                if not f['eligible']:raise ValueError('All original CellBench folds required')
                tasks.append({'fold':tech+'_heldpg_'+str(amount).replace('.','p'),'source':tech,'counts':item['counts'],
                    'labels':f['nominal_fractions'],'pure':f['pure_components'],'groups':f['mix_ids'],'genes':item['gene_ids'],
                    'ids':np.asarray([r['cell_id'] for r in item['records']]),'reference':f['roles']['reference'],
                    'calibration':f['roles']['final_calibration'],'evaluation':f['roles']['evaluation']})
        floor=parent['source_yield_calibration']['minimum_share_floor']
    else:
        from emfm.data.independent_task import load_independent_cache
        from emfm.data.independent_embedding import load_independent_representation
        from emfm.data.cellbench_embedding import aggregate_visible_counts
        parent_path=Path('configs/independent-cellmix-v1.json');parent=json.loads(parent_path.read_text());data,folds,_=load_independent_cache(parent)
        if args.representation_cache:
            _,vocab,_,rep=load_independent_representation(args.representation_cache,sha256_file(parent_path),data['sample_ids'])
            data['values']=aggregate_visible_counts(data['values'],data['gene_ids'],vocab).toarray();data['gene_ids']=vocab['symbols']
            support={'config_sha256':rep['config_sha256'],'scope':'Exact native vocabulary before final token selection'}
        for name,f in folds.items():
            tasks.append({'fold':name,'source':'gse220605','counts':sparse.csr_matrix(data['values']),'labels':data['labels'],
                'pure':data['pure_components'],'groups':data['groups'],'genes':data['gene_ids'],'ids':data['sample_ids'],
                'reference':f['reference'],'calibration':f['training_mixture'],'evaluation':f['evaluation']})
        floor=parent['calibration']['minimum_share']
    output=Path('runs/author-dwls')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'dataset':args.dataset,
        'protocol':plan,'protocol_sha256':sha256_file(args.protocol),'parent_protocol_sha256':sha256_file(parent_path),
        'author_source':author,'support':support,'scope':plan['scope']}
    (output/'config.json').write_text(json.dumps(config,indent=2));cache={};metrics=[];fits=[]
    for task in tasks:
        folder=output/task['fold'];folder.mkdir();x=task['counts'];query=task['evaluation'];cal=task['calibration'];nominal=task['labels']
        if set(query)&(set(cal)|set(task['reference'])):raise ValueError('Outer queries must be excluded from references and calibration')
        signatures=pure_cpm_signatures(x,task['reference'],task['pure'],nominal.shape[1],plan['pooled_pseudocount_per_gene'])
        predictions={};calibrations={};profiles={}
        for name in plan['profiles']:
            signature=signatures[name];visible=signature.sum(axis=1)>0;s=signature[visible]
            key=task['source']+':'+name+':'+hashlib.sha256(s.tobytes()+visible.tobytes()).hexdigest()
            weights=[]
            for row in np.concatenate([cal,query]):
                one_key=(key,int(row))
                if one_key not in cache:
                    value=x[row].toarray().ravel().astype(float)
                    if value.sum()<=0:raise ValueError('Positive mixture library required')
                    one=perf_counter();w=np.asarray(solver(s,value[visible]/value.sum()*1e6),dtype=float)
                    if w.shape!=(nominal.shape[1],) or not np.isfinite(w).all() or np.any(w<0) or not np.isclose(w.sum(),1,rtol=0,atol=1e-8):
                        raise ValueError('Finite normalized original author DWLS output required')
                    cache[one_key]=w;fits.append({'fold_first_computed':task['fold'],'profile':name,'sample_id':str(task['ids'][row]),'seconds':perf_counter()-one})
                weights.append(cache[one_key])
            weights=np.asarray(weights)
            gain=(source_yield_calibration(weights[:len(cal)],nominal[cal],floor) if args.dataset=='cellbench' else
                  logratio_source_yields(weights[:len(cal)],nominal[cal],task['groups'][cal],floor))
            predictions[name+'_raw']=weights[len(cal):]
            predictions[name+'_calibrated']=rna_fractions_from_read_weights(weights[len(cal):],gain['relative_source_yields'])
            calibrations[name]=gain;profiles[name]=signature
        np.savez_compressed(folder/'signatures.npz',gene_ids=task['genes'],**profiles)
        np.savez_compressed(folder/'predictions.npz',**predictions,nominal_fractions=nominal[query],cell_ids=task['ids'][query],composition_groups=task['groups'][query])
        (folder/'split.json').write_text(json.dumps({role:task['ids'][task[role]].tolist() for role in ('reference','calibration','evaluation')},indent=2))
        (folder/'calibration.json').write_text(json.dumps(calibrations,default=lambda v:v.tolist() if hasattr(v,'tolist') else v,indent=2))
        for name,prediction in predictions.items():
            mse=fraction_mse(prediction,nominal[query],task['groups'][query]);metrics.append({'fold':task['fold'],'model':name,
                'nominal_fraction_macro_mse':mse,'nominal_fraction_macro_rmse':float(np.sqrt(mse)),
                'component_mse':np.mean((prediction-nominal[query])**2,axis=0).tolist(),'scope':plan['scope']})
        print('author_dwls_fold_complete='+task['fold'],flush=True)
    (output/'fit_diagnostics.json').write_text(json.dumps(fits,indent=2))
    with (output/'metrics.jsonl').open('w') as f:
        for row in metrics:f.write(json.dumps(row)+'\n')
    artifacts={p.relative_to(output).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.rglob('*') if p.is_file() and p.name!='config.json'}
    done={**config,'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'eligible_folds':len(tasks),
          'individual_author_fits':len(fits),'fit_seconds_once':sum(r['seconds'] for r in fits),'seconds':perf_counter()-started}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
