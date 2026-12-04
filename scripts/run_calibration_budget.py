"""Matched calibration-library or composition budgets on the independent task."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter


def successful_run(folder):
    from emfm.data.download import sha256_file
    folder=Path(folder);c=json.loads((folder/'config.json').read_text());d=json.loads((folder/'completed.json').read_text())
    s=json.loads(Path('logs/job-'+d['job_id']+'-status.json').read_text())
    if s['exit_code']!=0 or s['source_commit']!=d['commit'] or c['commit']!=d['commit'] or sha256_file(folder/'config.json')!=d['config_sha256']:
        raise ValueError('Independent successful baseline anchor required')
    for name,r in d['artifacts'].items():
        p=folder/name
        if p.stat().st_size!=r['size'] or sha256_file(p)!=r['sha256']:raise ValueError('Baseline anchor artifact integrity required')
    return c,d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--representation-cache',type=Path,required=True);p.add_argument('--count-anchor',type=Path,required=True)
    p.add_argument('--readout-anchor',type=Path,required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--protocol',type=Path,default=Path('configs/independent-calibration-budget-v1.json'));args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real calibration-budget evaluation requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.independent_task import load_independent_cache,generic_reference_profiles
    from emfm.data.independent_embedding import load_independent_representation
    from emfm.models.count_mixture import fit_count_mixture
    from emfm.models.deconvolution_baselines import log_library_counts,fraction_mse,predict_ridge,predict_rbf
    from emfm.models.calibration_budget import calibration_prefix,calibration_composition_prefix,allocation_predictions
    started=perf_counter();plan=json.loads(args.protocol.read_text());parent_path=Path(plan['parent_protocol']);parent=json.loads(parent_path.read_text())
    if plan['schema_version']==1:
        unit='library';budgets=plan['mixture_label_budgets'];full_budget=15;allocate=calibration_prefix
    elif plan['schema_version']==2 and plan.get('budget_unit')=='composition':
        unit='composition';budgets=plan['composition_label_budgets'];full_budget=5;allocate=calibration_composition_prefix
    else:raise ValueError('Explicit supported calibration budget unit required')
    if (not budgets or any(type(n) is not int for n in budgets) or budgets!=sorted(set(budgets))
            or budgets[0]<1 or budgets[-1]!=full_budget
            or not plan['allocation_seeds'] or len(set(plan['allocation_seeds']))!=len(plan['allocation_seeds'])):
        raise ValueError('Complete fixed calibration budgets including original15-library anchor required')
    data,folds,source=load_independent_cache(parent);labels=data['labels'];ids=data['sample_ids'];groups=data['groups']
    arrays,_,rep_config,rep=load_independent_representation(args.representation_cache,sha256_file(parent_path),ids)
    count_config,count_done=successful_run(args.count_anchor);anchor_config,anchor_done=successful_run(args.readout_anchor)
    if (count_config['protocol_sha256']!=sha256_file(parent_path) or anchor_config['protocol_sha256']!=sha256_file(parent_path)
            or anchor_config['representation_config_sha256']!=rep['config_sha256'] or len(folds)!=6):
        raise ValueError('Exact original count/readout task and native representation anchors required')
    cell=rep['layout']['cell'];ds=rep['layout']['dataset'];embedding=arrays['embeddings']
    if embedding.shape!=(len(ids),cell+ds) or min(cell,ds)<1:raise ValueError('Exact native cell/dataset layout required')
    spaces={'native-cell':embedding[:,:cell],'native-full':embedding,'native-dataset':embedding[:,cell:],
            'raw-all-original':log_library_counts(data['values'])}
    reference=folds[parent['mixtures'][0]]['reference'];x=data['values'];k=labels.shape[1]
    for fold in folds.values():np.testing.assert_array_equal(fold['reference'],reference)
    profiles=generic_reference_profiles(x,reference,data['pure_components'],k,parent['reference_pseudocount'])
    mixed=np.sort(np.concatenate([f['evaluation'] for f in folds.values()]));weights=np.zeros((len(ids),k));diagnostics=[]
    for row in mixed:
        result=fit_count_mixture(x[row],profiles,solver='squarem',max_iter=parent['count_max_iter'],tol=parent['count_tolerance'])
        if not result['converged']:raise ValueError('Original converged count fit required')
        weights[row]=result['weights'];diagnostics.append({'sample_id':str(ids[row]),**result})
    output=Path('runs/calibration-budget')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
        'protocol_sha256':sha256_file(args.protocol),'parent_protocol_sha256':sha256_file(parent_path),
        'representation_config_sha256':rep['config_sha256'],'count_anchor_config_sha256':count_done['config_sha256'],
        'readout_anchor_config_sha256':anchor_done['config_sha256'],'scope':plan['scope']}
    (output/'config.json').write_text(json.dumps(config,indent=2));cache={};metrics=[];allocations=[];anchors=set()
    serialize=lambda v:v.tolist() if hasattr(v,'tolist') else v
    for name,fold in folds.items():
        for seed in plan['allocation_seeds']:
            for budget in budgets:
                selected=allocate(fold['training_mixture'],groups,ids,budget,seed);key=(name,tuple(sorted(selected)))
                allocation_size={'budget_unit':unit,'budget_value':budget,'calibration_libraries':len(selected),
                                 'distinct_calibration_compositions':len(np.unique(groups[selected])),
                                 'mixed_labels':len(selected)}
                if key not in cache:
                    one=perf_counter();predictions,gain,selections,models=allocation_predictions(weights,spaces,labels,fold,groups,selected,parent)
                    case=hashlib.sha256((name+':'+','.join(str(i) for i in sorted(selected))).encode()).hexdigest()[:20]
                    folder=output/case;folder.mkdir();native=selections['native-inner-selected']['selected_feature_space']
                    np.savez_compressed(folder/'native-selected-model.npz',**models[native])
                    with np.load(folder/'native-selected-model.npz',allow_pickle=False) as z:model={key:z[key] for key in z.files}
                    predict=predict_ridge if selections[native]['selected']['kernel']=='linear' else predict_rbf
                    np.testing.assert_allclose(predict(spaces[native][fold['evaluation']],model),predictions['native-inner-selected'],atol=1e-10,rtol=1e-10)
                    np.savez_compressed(folder/'predictions.npz',**predictions,nominal_fractions=labels[fold['evaluation']],cell_ids=ids[fold['evaluation']])
                    (folder/'selection.json').write_text(json.dumps(selections,indent=2))
                    (folder/'calibration.json').write_text(json.dumps(gain,default=serialize,indent=2))
                    cache[key]=(case,predictions,perf_counter()-one)
                case,predictions,seconds=cache[key]
                if budget==full_budget and name not in anchors:
                    with np.load(args.count_anchor/name/'predictions.npz',allow_pickle=False) as old:
                        np.testing.assert_array_equal(old['cell_ids'],ids[fold['evaluation']])
                        np.testing.assert_allclose(old['squarem_cell_calibrated'],predictions['count-calibrated'],atol=1e-8,rtol=1e-8)
                    with np.load(args.readout_anchor/name/'predictions.npz',allow_pickle=False) as old:
                        np.testing.assert_array_equal(old['cell_ids'],ids[fold['evaluation']])
                        for feature in spaces:np.testing.assert_allclose(old[feature],predictions[feature],atol=1e-8,rtol=1e-8)
                        np.testing.assert_allclose(old['native-inner-selected'],predictions['native-inner-selected'],atol=1e-8,rtol=1e-8)
                    anchors.add(name)
                allocations.append({'fold':name,'allocation_seed':seed,**allocation_size,'case':case,
                    'reference_ids':ids[fold['reference']].tolist(),'selected_mixture_ids':ids[selected].tolist(),'query_ids':ids[fold['evaluation']].tolist()})
                for model,prediction in predictions.items():
                    mse=fraction_mse(prediction,labels[fold['evaluation']],groups[fold['evaluation']])
                    metrics.append({'fold':name,'allocation_seed':seed,**allocation_size,'model':model,'nominal_fraction_macro_mse':mse,
                        'nominal_fraction_macro_rmse':float(np.sqrt(mse)),'case':case,'cached_unique_fit_seconds':seconds,'scope':plan['scope']})
        print('budget_outer_fold_complete='+name,flush=True)
    if anchors!=set(folds):raise ValueError('Every original full-budget anchor must reproduce')
    for filename,rows in [('metrics.jsonl',metrics),('allocations.jsonl',allocations)]:
        with (output/filename).open('w') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
    (output/'count_fit_diagnostics.json').write_text(json.dumps(diagnostics,default=serialize))
    artifacts={p.relative_to(output).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in output.rglob('*') if p.is_file() and p.name!='config.json'}
    done={**config,'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'eligible_folds':len(folds),
          'full_budget_prediction_anchors_verified':sorted(anchors),'unique_allocations_fitted':len(cache),
          'all_count_fits_converged':True,'seconds':perf_counter()-started}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
