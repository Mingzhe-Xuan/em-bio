"""Run every fixed matched-reference/calibration platform-transfer case in Slurm."""
import argparse
import json
import os
from pathlib import Path
import shutil
from time import perf_counter


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,default=lambda x:x.tolist()),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=Path('configs/cellbench-platform-shift-v1.json'))
    parser.add_argument('--family',required=True);parser.add_argument('--run-id',required=True)
    parser.add_argument('--shared-memory-output',action='store_true',help='Private node-local volatile output; full SFTP adoption required')
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Real platform-transfer fitting requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):parser.error('Basename run ID required')
    import numpy as np
    from scipy.optimize import nnls
    from emfm.data.cellbench_task import load_cellbench_cache,reference_profiles
    from emfm.data.cross_platform import matched_platform_cases
    from emfm.data.download import sha256_file
    from emfm.data.geneformer_embeddings import successful_record,load_embedding_cache,measured_views
    from emfm.models.compact_readout import pack_readout,restore_readout
    from emfm.models.count_mixture import fit_count_mixture,rna_fractions_from_read_weights
    from emfm.models.deconvolution_baselines import (
        fraction_mse,log_library_counts,predict_ridge,predict_rbf,source_yield_calibration)
    from emfm.models.native_view_readout import fit_native_views
    started=perf_counter();plan=json.loads(args.protocol.read_text());counts_path=Path(plan['counts_protocol'])
    if (plan['schema_version']!=1 or sha256_file(counts_path)!=plan['counts_protocol_sha256']
            or plan['allocation_seeds']!=[0,1,2,3,4] or args.family not in plan['families']
            or plan['kernels']!=['linear','rbf']):
        raise ValueError('Complete frozen transfer protocol and family required')
    original=json.loads(counts_path.read_text())
    data,source_config,source=load_cellbench_cache(original['cache_directory'],original['cache_config_sha256'])
    if source_config['author_git_commit']!=original['source_design']['author_commit']:
        raise ValueError('Original author design revision required')
    audit_spec=plan['design_audit'];audit_dir=Path(audit_spec['directory'])
    audit_config,audit_done=successful_record(audit_dir)
    if (audit_done['config_sha256']!=audit_spec['config_sha256']
            or set(audit_done['artifacts'])!={'audit.json'}
            or sha256_file(audit_dir/'audit.json')!=audit_spec['report_sha256']
            or audit_config['source_config_sha256']!=source['config_sha256']
            or audit_config['protocol_sha256']!=sha256_file(counts_path)):
        raise ValueError('Exact independently successful pre-fit source audit required')
    arrays,cases,allocation=matched_platform_cases(data,original,plan)
    if len(cases)!=80 or sum(len(c['queries']) for c in cases)!=160:
        raise ValueError('All80 trained cases and160 original target folds required')
    family=plan['families'][args.family];representation=None;ids=arrays['sample_ids']
    if args.family=='classical':views={'raw-common-genes':log_library_counts(arrays['counts'])}
    elif args.family.startswith('state-'):
        from emfm.data.cellbench_embedding import load_representation_cache
        encoded,_,encoding,record=load_representation_cache(family['cache'],sha256_file(counts_path),ids)
        width=family['cell_width'];x=encoded['embeddings']
        if record['config_sha256']!=family['config_sha256'] or x.shape!=(len(ids),width+family['dataset_width']):
            raise ValueError('Exact declared State family cache and native layout required')
        views={'cell':x[:,:width],'full':x,'dataset':x[:,width:]};representation=record['config_sha256']
    else:
        values,axes,encoding,record=load_embedding_cache(family['cache'])
        if (encoding['dataset']!='cellbench' or encoding['model_version']!=family['model_version']
                or encoding['asset_manifest_sha256']!=sha256_file(family['asset_manifest'])
                or encoding['source']['protocol_sha256']!=sha256_file(counts_path)
                or encoding['source']['source_config_sha256']!=source['config_sha256']
                or ('config_sha256' in family and record['config_sha256']!=family['config_sha256'])):
            raise ValueError('Exact declared native-gated publisher family and original inputs required')
        views=measured_views(values,axes,ids);representation=record['config_sha256']
    # Keep the original persistent disk reserve plus an upper bound for this run's compact heads.
    expected_bytes=80*sum(8*(5*x.shape[1]+3*max(len(c['final']) for c in cases)) for x in views.values())+64*1024**2
    if args.shared_memory_output:
        from emfm.infrastructure.audit_workspace import shared_task_output
        output=shared_task_output(Path.cwd(),args.run_id,'platform-shift',
            minimum_free_bytes=max(128*1024**2,2*expected_bytes))
    else:
        if shutil.disk_usage('.').free<8*1024**3+expected_bytes:
            raise RuntimeError('Insufficient persistent scratch above the original8GiB reserve')
        output=Path('runs/platform-shift')/args.run_id
    output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'family':args.family,
        'protocol_sha256':sha256_file(args.protocol),'protocol':plan,'counts_protocol_sha256':sha256_file(counts_path),
        'source_config_sha256':source['config_sha256'],'design_audit_config_sha256':audit_done['config_sha256'],
        'representation_config_sha256':representation,'views':list(views),'trained_cases':80,'target_folds':160,
        'output_directory':str(output.resolve()),'ephemeral_output':args.shared_memory_output,
        'node':os.environ.get('SLURMD_NODENAME') or os.environ.get('SLURM_JOB_NODELIST'),
        'scope':'Matched technical platform stress, RNA-mass fractions, no biological-independent or new-algorithm claim'}
    write_json(output/'config.json',config);write_json(output/'allocation.json',allocation)
    np.savez_compressed(output/'axes.npz',sample_ids=ids,gene_ids=arrays['gene_ids'])
    metrics=[];count_cache={};count_seconds={};count_options=plan['classical']
    for case in cases:
        folder=output/case['name'];folder.mkdir();query=case['query'];labels=arrays['nominal_fractions'];groups=arrays['mix_ids']
        predictions,models,selections,seconds=fit_native_views(views,labels,groups,case['inner'],case['final'],query,
            plan['alphas'],plan['rbf_bandwidths'])
        for name,model in models.items():
            path=folder/(name+'_model.npz');np.savez_compressed(path,**pack_readout(model,views[name],case['final']))
            with np.load(path,allow_pickle=False) as saved:
                restored=restore_readout({k:saved[k] for k in saved.files},views[name],case['final'])
            predict=predict_rbf if selections[name]['selected']['kernel']=='rbf' else predict_ridge
            np.testing.assert_allclose(predict(views[name][query],restored),predictions[name],atol=1e-10,rtol=1e-10)
        if args.family=='classical':
            predictions.pop('native-inner-selected');seconds.pop('native-inner-selected');selections.pop('native-inner-selected')
            key=(case['seed'],case['held_amount_pg'],case['reference_platform'])
            if key not in count_cache:
                fit_started=perf_counter()
                relatives=[c for c in cases if (c['seed'],c['held_amount_pg'],c['reference_platform'])==key]
                needed=np.unique(np.concatenate([np.r_[c['calibration'],c['query']] for c in relatives]))
                profiles=reference_profiles(arrays['counts'],case['reference'],arrays['pure_components'],
                    count_options['reference_pseudocount']);weights={};diagnostics={}
                for method in ('count-em','count-nnls'):
                    fitted=[];trace=[];one_started=perf_counter()
                    for row in needed:
                        values=arrays['counts'][row].toarray().ravel()
                        if method=='count-em':
                            result=fit_count_mixture(values,profiles,solver=count_options['solver'],
                                max_iter=count_options['max_iter'],tol=count_options['tolerance'])
                            trace.append({'sample_id':str(ids[row]),**{k:result[k] for k in
                                ('iterations','converged','frank_wolfe_gap_per_read','seconds')},
                                'initial_objective':result['objective_history_per_read'][0],
                                'final_objective':result['objective_history_per_read'][-1]});fitted.append(result['weights'])
                        else:
                            w,residual=nnls(profiles,values/values.sum(),maxiter=1000)
                            if w.sum()<=0:raise ValueError('Nonempty NNLS solution required')
                            fitted.append(w/w.sum());trace.append({'sample_id':str(ids[row]),'residual_l2':float(residual)})
                    weights[method]=np.asarray(fitted);diagnostics[method]=trace
                    count_seconds[(key,method)]=perf_counter()-one_started
                cache_folder=output/('count_seed'+str(key[0])+'_held'+str(key[1]).replace('.','p')+'_ref'+key[2]);cache_folder.mkdir()
                np.savez_compressed(cache_folder/'reference.npz',profiles=profiles,reference_rows=case['reference'])
                np.savez_compressed(cache_folder/'raw_weights.npz',sample_ids=ids[needed],source_rows=needed,**weights)
                write_json(cache_folder/'fit_diagnostics.json',diagnostics)
                count_cache[key]=(needed,weights);count_seconds[(key,'shared')]=perf_counter()-fit_started
            needed,weights=count_cache[key];indices={row:i for i,row in enumerate(needed)};calibrations={}
            for method,values in weights.items():
                raw=values[[indices[i] for i in query]];cal=values[[indices[i] for i in case['calibration']]]
                gain=source_yield_calibration(cal,labels[case['calibration']],count_options['calibration_floor'])
                predictions[method+'-raw']=raw
                predictions[method+'-calibrated']=rna_fractions_from_read_weights(raw,gain['relative_source_yields'])
                seconds[method+'-raw']=seconds[method+'-calibrated']=count_seconds[(key,method)]
                calibrations[method]=gain
            predictions['uniform']=np.full((len(query),3),1/3);seconds['uniform']=0.
            write_json(folder/'calibration.json',calibrations)
        write_json(folder/'split.json',{'reference':ids[case['reference']],'calibration':ids[case['calibration']],
            'final':ids[case['final']],'query':ids[query],
            'inner':[{'training':ids[a],'validation':ids[b]} for a,b in case['inner']]})
        write_json(folder/'selection.json',selections)
        np.savez_compressed(folder/'predictions.npz',sample_ids=ids[query],nominal_fractions=labels[query],
            composition_groups=groups[query],query_platforms=arrays['platforms'][query],**predictions)
        for tech,original_query in case['queries'].items():
            mask=arrays['platforms'][query]==tech;np.testing.assert_array_equal(query[mask],original_query)
            for name,prediction in predictions.items():
                mse=fraction_mse(prediction[mask],labels[query[mask]],groups[query[mask]])
                metrics.append({'case':case['name'],'seed':case['seed'],'held_amount_pg':case['held_amount_pg'],
                    'reference_platform':case['reference_platform'],'calibration_platform':case['calibration_platform'],
                    'query_platform':tech,'reference_matched':case['reference_platform']==tech,
                    'calibration_matched':case['calibration_platform']==tech,'family':args.family,'model':name,
                    'nominal_fraction_macro_mse':mse,'nominal_fraction_macro_rmse':float(np.sqrt(mse)),
                    'query_wells':int(mask.sum()),'checkpoint_replay_verified':name in models or name=='native-inner-selected',
                    'fit_seconds_shared':seconds[name],
                    'fit_seconds_scope':('Raw count weights shared across both calibration and query platforms'
                        if name.startswith('count-') else 'Readout fit shared across both query platforms')})
        print(json.dumps({'case_finished':case['name'],'cases':len(list(output.glob('seed*/predictions.npz')))}),flush=True)
    with (output/'metrics.jsonl').open('w',encoding='utf-8') as stream:
        for row in metrics:stream.write(json.dumps(row)+'\n')
    done={**config,'config_sha256':sha256_file(output/'config.json'),'seconds':perf_counter()-started,
        'unique_count_reference_fits':len(count_cache),'artifacts':{p.relative_to(output).as_posix():
            {'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.rglob('*')
            if p.is_file() and p.name!='config.json'}}
    write_json(output/'completed.json',done);print(json.dumps({'completed':str(output),'seconds':done['seconds']}),flush=True)


if __name__=='__main__':main()
