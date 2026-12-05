"""Slurm-only standard count/reference/author controls for raw clinical observables."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def write(path,value):
    path.write_text(json.dumps(value,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else v))


def main():
    started=perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('configs/clinical-flow-classical-v1.json'))
    p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--rscript',type=Path,required=True)
    p.add_argument('--run-id',required=True);p.add_argument('--archive-directory',type=Path,default=Path('cache/foundation-source-archives'))
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real biological feature fitting and evaluation require Slurm')
    import numpy as np
    from scipy import sparse
    from emfm.data.download import sha256_file
    from emfm.data.geneformer_embeddings import successful_record
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.models.count_mixture import fit_count_mixture
    from emfm.models.author_emixed import author_emixed_rna
    from emfm.models.deconvolution_baselines import log_library_counts
    from emfm.models.observable_readout import fit_observable_views,predict_observables
    from emfm.models.compact_readout import pack_readout,restore_readout
    plan=json.loads(args.plan.read_text());protocol=json.loads(Path(plan['protocol']).read_text())
    source,done=successful_record(plan['input_directory']);parent=Path(plan['input_directory'])
    if (sha256_file(plan['protocol'])!=plan['protocol_sha256'] or source['protocol_sha256']!=plan['protocol_sha256']
            or done['config_sha256']!=plan['input_config_sha256'] or not done['count_cache_replay_verified']
            or done['model_prediction_fit_performed'] or plan['maximum_output_bytes']!=128*1024**2 or plan['scratch_bytes']<256*1024**2):
        raise ValueError('Exact successful original clinical input cache and prospective protocol required')
    with np.load(parent/'axes.npz',allow_pickle=False) as z:axes={k:z[k] for k in z.files}
    with np.load(parent/'reference-model.npz',allow_pickle=False) as z:reference={k:z[k] for k in z.files}
    counts=sparse.load_npz(parent/'rna-counts.npz');y=axes['observed_flow'];ids=axes['sample_ids'].tolist()
    roles=json.loads((parent/'donor-roles.json').read_text());index={s:i for i,s in enumerate(ids)}
    if (counts.shape[0]!=protocol['expected_counts']['paired_subjects'] or y.shape!=(len(ids),len(protocol['targets']))
            or axes['target_names'].tolist()!=protocol['targets'] or len(index)!=len(ids)
            or len(roles)!=protocol['outer_split']['folds'] or sorted(s for r in roles for s in r['query'])!=sorted(ids)
            or not np.isfinite(y).all() or np.any((y<0)|(y>1))):
        raise ValueError('Complete original unique donors, readouts and outer query coverage required')
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'clinical-flow-comparison',args.run_id,
        estimated_output_bytes=plan['maximum_output_bytes'],scratch_bytes=plan['scratch_bytes'])
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'plan':plan,'plan_path':str(args.plan),'plan_sha256':sha256_file(args.plan),'protocol_sha256':plan['protocol_sha256'],
        'input_directory':str(parent),'input_config_sha256':done['config_sha256'],'persistent_storage':storage,
        'rscript':str(args.rscript),'family':'classical-raw-flow-observables','scope':plan['scope'],
        'timing_scope':'main entry including imports/cache verification/reference fitting/all-fold heads/artifacts; excludes interpreter startup and original input-cache preparation'}
    write(output/'config.json',config)
    common=counts[:,reference['rna_common_columns']].toarray();phi=reference['reference_signature'];features={};diagnostics={}
    feature_started=perf_counter()
    for name,key in (('count-em','em'),('same-objective-direct','direct')):
        settings=plan[key];fitted=[fit_count_mixture(row,phi,solver=settings['solver'],max_iter=settings['max_iter'],tol=settings['tolerance']) for row in common]
        diagnostics[name]=[{k:v for k,v in item.items() if k!='weights'} for item in fitted]
        write(output/'count-fit-diagnostics.json',diagnostics)
        if not all(item['converged'] for item in fitted):raise ValueError('All prespecified count fits must converge; retain failed diagnostics')
        features[name]=np.stack([item['weights'] for item in fitted])
    native=author_emixed_rna(common,phi,args.archive_directory,args.rscript,
        iterations=plan['emixed']['iterations'],stopping=plan['emixed']['stopping'],scratch_directory=output)
    features['emixed-rna']=native['native_read_fractions'];features['raw-expression']=log_library_counts(counts)
    write(output/'native-emixed.json',{k:v for k,v in native.items() if k not in ('native_read_fractions','paper_cell_size_corrected_fractions')})
    np.savez_compressed(output/'features.npz',**features)
    feature_seconds=perf_counter()-feature_started;metrics=[];coverage={};budget_set={*protocol['label_budget']['secondary'],protocol['label_budget']['primary']}
    for role in roles:
        query=np.asarray([index[s] for s in role['query']],dtype=int)
        if {b['subjects_with_observed_labels'] for b in role['label_budgets']}!=budget_set:raise ValueError('All frozen label budgets required')
        for budget in role['label_budgets']:
            number=budget['subjects_with_observed_labels'];folder=output/role['fold']/str(number);folder.mkdir(parents=True)
            final=np.asarray([index[s] for s in budget['selected_ids']],dtype=int)
            if len(final)!=number:raise ValueError('Exact fixed subject-label budget required')
            inner=[([index[s] for s in item['training']],[index[s] for s in item['validation']]) for item in budget['inner']]
            visible=np.full_like(y,np.nan);visible[final]=y[final]
            predicted,models,selections,seconds=fit_observable_views(features,visible,inner,final,query,protocol['head']['ridge_alphas'],protocol['head']['rbf_bandwidths'])
            predicted.pop('inner-selected');predicted['training-mean']=np.tile(y[final].mean(axis=0),(len(query),1))
            for name,model in models.items():
                checkpoint=pack_readout(model,features[name],final);np.savez_compressed(folder/(name+'-head.npz'),**checkpoint)
                with np.load(folder/(name+'-head.npz'),allow_pickle=False) as z:restored=restore_readout({k:z[k] for k in z.files},features[name],final)
                np.testing.assert_allclose(predict_observables(features[name][query],restored),predicted[name],rtol=0,atol=1e-12)
            np.savez_compressed(folder/'predictions.npz',**predicted,observed=y[query],sample_ids=axes['sample_ids'][query])
            write(folder/'selection.json',selections);write(folder/'roles.json',{'fold':role,'budget':number,'final_rows':final,'query_rows':query})
            for name,prediction in predicted.items():
                error=(prediction-y[query])**2
                metrics.append({'fold':role['fold'],'label_subjects':number,'model':name,'query_subjects':len(query),
                    'mean_squared_error':float(error.mean()),'per_target_mse':error.mean(axis=0),
                    'head_seconds':seconds.get(name,0),'checkpoint_replay_verified':name in models or name=='training-mean'})
            coverage.setdefault(number,[]).extend(query.tolist())
            print('clinical_fold_budget_complete='+role['fold']+':'+str(number),flush=True)
    if any(sorted(v)!=list(range(len(ids))) for v in coverage.values()) or set(coverage)!=budget_set:
        raise ValueError('Every donor must have exactly one held-out prediction per frozen budget')
    write(output/'metrics.json',metrics)
    artifacts={p.relative_to(output).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.rglob('*') if p.is_file() and p.name!='config.json'}
    if sum(a['size'] for a in artifacts.values())>plan['maximum_output_bytes']:raise ValueError('Clinical results exceed reserved payload')
    complete={**config,'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,
        'eligible_folds':len(roles),'label_budgets':sorted(coverage),'heldout_donors_per_budget':len(ids),'metrics_rows':len(metrics),
        'all_numeric_heads_replayed':True,'feature_seconds':feature_seconds,'seconds':perf_counter()-started}
    write(output/'completed.json',complete);print(json.dumps({'output':str(output),'seconds':complete['seconds'],'complete':True}),flush=True)


if __name__=='__main__':main()
