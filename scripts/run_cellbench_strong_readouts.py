"""Post-pilot inner-selected native/raw linear and nonlinear RNA fraction readouts."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=Path('configs/cellbench-strong-readout-v1.json'))
    parser.add_argument('--representation-cache',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--report-native-parts',action='store_true',help='Also evaluate each fixed native subspace with inner-selected hyperparameters')
    parser.add_argument('--native-input-features',action='store_true')
    parser.add_argument('--reference-representation-cache',type=Path)
    args=parser.parse_args()
    if args.native_input_features and args.reference_representation_cache is None:parser.error('Native input control requires the original reference representation cache')
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Real stronger readouts require Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):parser.error('Basename run ID required')
    import numpy as np
    from emfm.data.cellbench_task import load_cellbench_cache,split_cellbench_records,reference_validation_split
    from emfm.data.cellbench_embedding import load_representation_cache,aggregate_visible_counts
    from emfm.data.download import sha256_file
    from emfm.models.deconvolution_baselines import fit_ridge_path,predict_ridge,fit_rbf_path,predict_rbf,log_library_counts,fraction_mse

    started=perf_counter();plan=json.loads(args.protocol.read_text());counts_path=Path(plan['counts_protocol'])
    if (plan['schema_version']!=1 or set(plan['kernels'])!={'linear','rbf'}
            or set(plan['native_feature_spaces'])!={'cell','full','dataset'}
            or set(plan['raw_feature_spaces'])!={'all-human','native-vocabulary'}
            or plan['minimum_inner_pure_wells']!={'training_per_source':3,'validation_per_source':1}):
        raise ValueError('Complete stronger native/raw protocol and fixed inner sample minima required')
    counts_plan=json.loads(counts_path.read_text());data,_,_=load_cellbench_cache(counts_plan['cache_directory'],counts_plan['cache_config_sha256'])
    ids=[tech+':'+r['cell_id'] for tech in counts_plan['platforms'] for r in data[tech]['records']]
    arrays,vocabularies,cache_config,cache_done=load_representation_cache(args.representation_cache,sha256_file(counts_path),ids)
    input_features=None;input_replay=None
    if args.native_input_features:
        from emfm.data.native_tokens import load_native_token_features,verify_native_replay
        old,old_vocab,old_config,old_done=load_representation_cache(args.reference_representation_cache,sha256_file(counts_path),ids)
        if Path(cache_config['model_dir']).name!=Path(old_config['model_dir']).name:raise ValueError('Same original native model required')
        for tech in vocabularies:
            for key in vocabularies[tech]:np.testing.assert_array_equal(vocabularies[tech][key],old_vocab[tech][key])
        input_replay={**verify_native_replay(arrays,old),'reference_config_sha256':old_done['config_sha256']}
        input_features=load_native_token_features(args.representation_cache,ids)
    model_key=Path(cache_config['model_dir']).name;layout=plan['layouts'][model_key]
    if arrays['embeddings'].shape[1]!=layout['cell']+layout['dataset'] or min(layout.values())<1:
        raise ValueError('Exact frozen native cell/dataset representation layout required')
    output=Path('runs/deconvolution')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    commit=os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    config={'schema_version':1,'commit':commit,'job_id':os.environ['SLURM_JOB_ID'],
        'protocol_sha256':sha256_file(args.protocol),'protocol':plan,'counts_protocol_sha256':sha256_file(counts_path),
        'representation_cache':str(args.representation_cache),'representation_config_sha256':cache_done['config_sha256'],
        'cache_config':cache_config,'report_native_parts':args.report_native_parts,'native_input_replay':input_replay,'scope':plan['stage']}
    (output/'config.json').write_text(json.dumps(config,indent=2));metrics=[];artifacts={};offset=0
    for tech in counts_plan['platforms']:
        item=data[tech];records=item['records'];features=arrays['embeddings'][offset:offset+len(records)];offset+=len(records)
        feature_started=perf_counter()
        spaces={'cell':features[:,:layout['cell']], 'full':features, 'dataset':features[:,layout['cell']:]}
        spaces['raw-all-human']=log_library_counts(item['counts'])
        common=aggregate_visible_counts(item['counts'],item['gene_ids'],vocabularies[tech])
        spaces['raw-native-vocabulary']=log_library_counts(common)
        shared_feature_seconds=perf_counter()-feature_started
        families={'native':plan['native_feature_spaces'],
                  'raw-all-human':['raw-all-human'],'raw-native-vocabulary':['raw-native-vocabulary']}
        if input_features is not None:
            spaces['native-input-bag']=input_features[offset-len(records):offset].toarray()
            families['native-input-bag']=['native-input-bag']
        for amount in counts_plan['held_amounts_pg']:
            fold=split_cellbench_records(records,item['fractions'],amount,counts_plan['split'])
            if not fold['eligible']:raise ValueError('Every frozen outer fold must remain eligible')
            roles=fold['roles'];nominal=fold['nominal_fractions'];query=roles['evaluation']
            pure_train,pure_validation=reference_validation_split(roles['reference'],fold['pure_components'],
                [r['cell_id'] for r in records],plan['inner_validation_pure_fraction'])
            inner=np.sort(np.concatenate([pure_train,roles['inner_calibration']]))
            validation=np.sort(np.concatenate([pure_validation,roles['validation']]))
            final=np.sort(np.concatenate([roles['reference'],roles['final_calibration']]))
            if set(inner)&set(validation) or (set(inner)|set(validation))&set(query):
                raise ValueError('Inner training, validation and outer RNA wells must be disjoint')
            fold_id=tech+'_heldpg_'+str(amount).replace('.','p');folder=output/fold_id;folder.mkdir()
            split={'outer_roles':{k:[records[i]['cell_id'] for i in rows] for k,rows in roles.items()},
                'inner_training':[records[i]['cell_id'] for i in inner],
                'inner_validation':[records[i]['cell_id'] for i in validation],
                'final_refit':[records[i]['cell_id'] for i in final]}
            (folder/'split.json').write_text(json.dumps(split,indent=2));predictions={};selections={}
            for family,space_names in families.items():
                method_started=perf_counter();choices=[]
                for space in space_names:
                    x=spaces[space]
                    for kernel in plan['kernels']:
                        candidates=(fit_ridge_path(x[inner],nominal[inner],plan['alphas']) if kernel=='linear'
                            else fit_rbf_path(x[inner],nominal[inner],plan['alphas'],plan['rbf_bandwidths']))
                        for model in candidates:
                            predict=predict_ridge if kernel=='linear' else predict_rbf
                            score=fraction_mse(predict(x[validation],model),nominal[validation],fold['mix_ids'][validation])
                            choices.append({'feature_space':space,'kernel':kernel,'alpha':model['alpha'],
                                'bandwidth':model.get('bandwidth'),'validation_macro_mse':score})
                outputs=[(family,choices)]
                if args.report_native_parts and family=='native':
                    outputs.extend(('native_'+space,[r for r in choices if r['feature_space']==space]) for space in space_names)
                selection_seconds=perf_counter()-method_started
                for output_family,subset in outputs:
                    refit_started=perf_counter()
                    selected=min(subset,key=lambda r:r['validation_macro_mse']);x=spaces[selected['feature_space']]
                    if selected['kernel']=='linear':
                        model=fit_ridge_path(x[final],nominal[final],[selected['alpha']])[0];predict=predict_ridge
                    else:
                        model=fit_rbf_path(x[final],nominal[final],[selected['alpha']],[selected['bandwidth']])[0];predict=predict_rbf
                    name=output_family+'_validation_selected_readout';predictions[name]=predict(x[query],model)
                    model_path=folder/(output_family+'_model.npz');np.savez_compressed(model_path,**model)
                    with np.load(model_path,allow_pickle=False) as saved:
                        replay=predict(x[query],{k:saved[k] for k in saved.files})
                    np.testing.assert_allclose(replay,predictions[name],atol=1e-10,rtol=1e-10)
                    seconds=selection_seconds+perf_counter()-refit_started
                    selections[output_family]={'choices':subset,'selected':selected}
                    mse=fraction_mse(predictions[name],nominal[query],fold['mix_ids'][query])
                    metrics.append({'fold':fold_id,'platform':tech,'held_amount_pg':amount,'model':name,
                        'nominal_fraction_macro_mse':mse,'nominal_fraction_macro_rmse':float(np.sqrt(mse)),
                        'task_seconds_including_selection_and_refit':seconds,'platform_feature_seconds_shared':shared_feature_seconds,
                        'selection_cost_scope':'Shared family candidate evaluation, not additive across fixed subspace controls',
                        'selected':selected,'checkpoint_replay_verified':True,'scope':plan['stage']})
            (folder/'selection.json').write_text(json.dumps(selections,indent=2))
            np.savez_compressed(folder/'predictions.npz',**predictions,nominal_fractions=nominal[query],
                cell_ids=np.asarray([records[i]['cell_id'] for i in query]),composition_groups=fold['mix_ids'][query])
            for p in folder.iterdir():artifacts[p.relative_to(output).as_posix()]={'size':p.stat().st_size,'sha256':sha256_file(p)}
    with (output/'metrics.jsonl').open('w') as handle:
        for row in metrics:handle.write(json.dumps(row)+'\n')
    artifacts['metrics.jsonl']={'size':(output/'metrics.jsonl').stat().st_size,'sha256':sha256_file(output/'metrics.jsonl')}
    done={'schema_version':1,'commit':commit,'job_id':os.environ['SLURM_JOB_ID'],
        'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,
        'eligible_folds':len({r['fold'] for r in metrics}),'seconds':perf_counter()-started,'scope':plan['stage']}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
