"""Frozen independent native/raw whole-composition nested readout comparison."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
    p.add_argument('--protocol',type=Path,default=Path('configs/independent-cellmix-v1.json'))
    p.add_argument('--representation-cache',type=Path,required=True)
    p.add_argument('--native-input-features',action='store_true');p.add_argument('--reference-representation-cache',type=Path);args=p.parse_args()
    if args.native_input_features and args.reference_representation_cache is None:p.error('Native input control requires original representation cache')
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real independent readout fitting requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.independent_task import load_independent_cache
    from emfm.data.independent_embedding import load_independent_representation
    from emfm.data.cellbench_embedding import aggregate_visible_counts
    from emfm.models.composition_readout import fit_composition_readout
    from emfm.models.deconvolution_baselines import log_library_counts,fraction_mse,predict_ridge,predict_rbf
    started=perf_counter();plan=json.loads(args.protocol.read_text());data,folds,_=load_independent_cache(plan)
    arrays,vocab,cache_config,rep=load_independent_representation(args.representation_cache,sha256_file(args.protocol),data['sample_ids'])
    cell=rep['layout']['cell'];ds=rep['layout']['dataset'];embedding=arrays['embeddings']
    if embedding.shape!=(36,cell+ds) or cell<1 or ds<1:raise ValueError('Exact native cell/dataset dimensions required')
    spaces={'native-cell':embedding[:,:cell],'native-full':embedding,'native-dataset':embedding[:,cell:],
        'raw-all-original':log_library_counts(data['values']),
        'raw-native-vocabulary':log_library_counts(aggregate_visible_counts(data['values'],data['gene_ids'],vocab))}
    input_replay=None
    if args.native_input_features:
        from emfm.data.native_tokens import load_native_token_features,verify_native_replay
        old,old_vocab,old_config,old_done=load_independent_representation(args.reference_representation_cache,sha256_file(args.protocol),data['sample_ids'])
        if Path(cache_config['model_dir']).name!=Path(old_config['model_dir']).name:raise ValueError('Same original native model required')
        for key in vocab:np.testing.assert_array_equal(vocab[key],old_vocab[key])
        input_replay={**verify_native_replay(arrays,old),'reference_config_sha256':old_done['config_sha256']}
        spaces['native-input-bag']=load_native_token_features(args.representation_cache,data['sample_ids']).toarray()
    output=Path('runs/independent-comparison')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    c={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(args.protocol),
       'representation_cache':str(args.representation_cache),'representation_config_sha256':rep['config_sha256'],
       'native_input_replay':input_replay,'scope':plan['scope']};(output/'config.json').write_text(json.dumps(c,indent=2));metrics=[]
    for mixture in plan['mixtures']:
        fold=folds[mixture];folder=output/mixture;folder.mkdir();predictions={};selections={};costs={}
        for name,x in spaces.items():
            one=perf_counter();prediction,model,selection=fit_composition_readout(x,data['labels'],fold,data['groups'],plan)
            predictions[name]=prediction;selections[name]=selection;costs[name]=perf_counter()-one
            file=folder/(name+'_model.npz');np.savez_compressed(file,**model)
            predict=predict_ridge if selection['selected']['kernel']=='linear' else predict_rbf
            with np.load(file,allow_pickle=False) as z:replay=predict(x[fold['evaluation']],{k:z[k] for k in z.files})
            np.testing.assert_allclose(replay,prediction,rtol=1e-10,atol=1e-10)
        native_names=('native-cell','native-full','native-dataset')
        native=min(native_names,key=lambda k:selections[k]['selected']['validation_macro_mse'])
        predictions['native-inner-selected']=predictions[native];selections['native-inner-selected']={'selected_feature_space':native}
        costs['native-inner-selected']=sum(costs[k] for k in native_names)
        (folder/'selection.json').write_text(json.dumps(selections,indent=2))
        (folder/'split.json').write_text(json.dumps({k:data['sample_ids'][v].tolist() for k,v in fold.items()},indent=2))
        np.savez_compressed(folder/'predictions.npz',**predictions,nominal_fractions=data['labels'][fold['evaluation']],
            cell_ids=data['sample_ids'][fold['evaluation']],composition_groups=data['groups'][fold['evaluation']])
        for name,prediction in predictions.items():
            y=data['labels'][fold['evaluation']];mse=fraction_mse(prediction,y,data['groups'][fold['evaluation']])
            metrics.append({'fold':mixture,'model':name,'nominal_fraction_macro_mse':mse,'nominal_fraction_macro_rmse':float(np.sqrt(mse)),
                'component_mse':np.mean((prediction-y)**2,axis=0).tolist(),'fold_selection_refit_seconds':costs[name],
                'checkpoint_replay_verified':True,'scope':plan['scope']})
    with (output/'metrics.jsonl').open('w') as f:
        for row in metrics:f.write(json.dumps(row)+'\n')
    artifacts={q.relative_to(output).as_posix():{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.rglob('*') if q.is_file() and q.name!='config.json'}
    result={**c,'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'eligible_folds':6,'seconds':perf_counter()-started}
    (output/'completed.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
