"""Full original six/eight-fold frozen native Geneformer readout comparison."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--representation-cache',type=Path,required=True)
    parser.add_argument('--run-id',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Real native readout fitting requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):parser.error('Basename run ID required')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.geneformer_embeddings import load_embedding_cache,measured_views
    from emfm.models.native_view_readout import fit_native_views
    from emfm.models.deconvolution_baselines import fraction_mse,predict_ridge,predict_rbf
    views,axes,encoding,encoded=load_embedding_cache(args.representation_cache)
    dataset=encoding['dataset'];folds=[]
    if dataset=='gse220605':
        from emfm.data.independent_task import load_independent_cache,nested_composition_roles
        protocol=Path('configs/independent-cellmix-v1.json');plan=json.loads(protocol.read_text())
        data,original,source=load_independent_cache(plan)
        spaces=measured_views(views,axes,data['sample_ids'])
        for name in plan['mixtures']:
            fold=original[name]
            folds.append({'name':name,'views':spaces,'labels':data['labels'],'groups':data['groups'],'ids':data['sample_ids'],
                'inner':[(train,validation) for _,train,validation in nested_composition_roles(fold,data['groups'])],
                'final':np.r_[fold['reference'],fold['training_mixture']],'query':fold['evaluation']})
        alphas=plan['ridge_alphas'];bandwidths=plan['rbf_bandwidths'];readout_protocol=protocol
    elif dataset=='cellbench':
        from emfm.data.cellbench_task import load_cellbench_cache,split_cellbench_records,reference_validation_split
        protocol=Path('configs/cellbench-counts-pilot-v1.json');plan=json.loads(protocol.read_text())
        readout_protocol=Path('configs/cellbench-strong-readout-v1.json');head=json.loads(readout_protocol.read_text())
        data,_,source=load_cellbench_cache(plan['cache_directory'],plan['cache_config_sha256'])
        all_ids=[tech+':'+r['cell_id'] for tech in plan['platforms'] for r in data[tech]['records']]
        aligned=measured_views(views,axes,all_ids);offset=0
        for tech in plan['platforms']:
            item=data[tech];n=len(item['records']);spaces={k:v[offset:offset+n] for k,v in aligned.items()};offset+=n
            ids=np.asarray([tech+':'+r['cell_id'] for r in item['records']])
            for amount in plan['held_amounts_pg']:
                fold=split_cellbench_records(item['records'],item['fractions'],amount,plan['split'])
                if not fold['eligible']:raise ValueError('All eight original outer folds required')
                roles=fold['roles'];train,validation=reference_validation_split(roles['reference'],fold['pure_components'],
                    [r['cell_id'] for r in item['records']],head['inner_validation_pure_fraction'])
                folds.append({'name':tech+'_heldpg_'+str(amount).replace('.','p'),'views':spaces,
                    'labels':fold['nominal_fractions'],'groups':fold['mix_ids'],'ids':ids,
                    'inner':[(np.sort(np.r_[train,roles['inner_calibration']]),np.sort(np.r_[validation,roles['validation']]))],
                    'final':np.sort(np.r_[roles['reference'],roles['final_calibration']]),'query':roles['evaluation']})
        alphas=head['alphas'];bandwidths=head['rbf_bandwidths']
    else:raise ValueError('Exact complete original task required')
    if (encoding['source']['protocol_sha256']!=sha256_file(protocol)
            or encoding['source']['source_config_sha256']!=source['config_sha256']
            or len(folds)!=(6 if dataset=='gse220605' else 8)):
        raise ValueError('Exact original task source and full six/eight-fold scope required')
    output=Path('runs/geneformer-comparison')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    started=perf_counter();config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'dataset':dataset,'model_version':encoding['model_version'],'representation_config_sha256':encoded['config_sha256'],
        'representation_cache':str(args.representation_cache),'protocol_sha256':sha256_file(protocol),
        'readout_protocol_sha256':sha256_file(readout_protocol),'feature_views':list(folds[0]['views']),
        'scope':'Frozen native family control with original inner selection; no fine-tuning or clinical claim'}
    (output/'config.json').write_text(json.dumps(config,indent=2));metrics=[]
    for fold in folds:
        folder=output/fold['name'];folder.mkdir()
        predictions,models,selections,seconds=fit_native_views(fold['views'],fold['labels'],fold['groups'],fold['inner'],
            fold['final'],fold['query'],alphas,bandwidths)
        for name,model in models.items():
            path=folder/(name+'_model.npz');np.savez_compressed(path,**model)
            predict=predict_ridge if selections[name]['selected']['kernel']=='linear' else predict_rbf
            with np.load(path,allow_pickle=False) as saved:replay=predict(fold['views'][name][fold['query']],{k:saved[k] for k in saved.files})
            np.testing.assert_allclose(replay,predictions[name],atol=1e-10,rtol=1e-10)
        ids=fold['ids'];query=fold['query']
        (folder/'split.json').write_text(json.dumps({'final':ids[fold['final']].tolist(),'query':ids[query].tolist(),
            'inner':[{'training':ids[a].tolist(),'validation':ids[b].tolist()} for a,b in fold['inner']]},indent=2))
        (folder/'selection.json').write_text(json.dumps(selections,indent=2))
        np.savez_compressed(folder/'predictions.npz',**predictions,nominal_fractions=fold['labels'][query],
            cell_ids=ids[query],composition_groups=fold['groups'][query])
        for name,prediction in predictions.items():
            mse=fraction_mse(prediction,fold['labels'][query],fold['groups'][query])
            metrics.append({'fold':fold['name'],'model':name,'nominal_fraction_macro_mse':mse,
                'nominal_fraction_macro_rmse':float(np.sqrt(mse)),'selection_refit_seconds':seconds[name],
                'checkpoint_replay_verified':True})
    with (output/'metrics.jsonl').open('w') as stream:
        for row in metrics:stream.write(json.dumps(row)+'\n')
    done={**config,'config_sha256':sha256_file(output/'config.json'),'eligible_folds':len(folds),'seconds':perf_counter()-started,
        'artifacts':{p.relative_to(output).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)}
                     for p in output.rglob('*') if p.is_file() and p.name!='config.json'}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
