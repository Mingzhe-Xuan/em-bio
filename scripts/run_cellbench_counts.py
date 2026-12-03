"""Run frozen known-reference RNA-mixture baselines in Slurm."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter


def serializable(value):
    if hasattr(value,'tolist'):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main():
    entry_started=perf_counter()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=Path('configs/cellbench-counts-pilot-v1.json'))
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--representation-cache',type=Path,help='Optional exact native-symbol count support control')
    parser.add_argument('--include-squarem',action='store_true',help='Add the frozen established squared-EM optimizer control')
    parser.add_argument('--squarem-only',action='store_true',help='Isolate accelerated EM pipeline cost; original complete benchmarks remain separate')
    args=parser.parse_args()
    if args.squarem_only and not args.include_squarem:
        parser.error('--squarem-only requires --include-squarem')
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real RNA-mixture fitting requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):
        parser.error('run-id must be a basename')
    import numpy as np
    from scipy.optimize import nnls
    from emfm.data.cellbench import COMPONENTS
    from emfm.data.cellbench_task import load_cellbench_cache,reference_profiles,split_cellbench_records
    from emfm.data.download import sha256_file
    from emfm.models.count_mixture import fit_count_mixture,rna_fractions_from_read_weights
    from emfm.models.deconvolution_baselines import (
        fit_ridge_path,predict_ridge,fraction_mse,log_library_counts,source_yield_calibration)

    started=perf_counter();plan=json.loads(args.protocol.read_text())
    if (plan['schema_version']!=1 or plan['component_order']!=list(COMPONENTS)
            or set(plan['platforms'])!={'celseq2','sortseq'} or len(plan['platforms'])!=2
            or sorted(plan['held_amounts_pg'])!=[3.75,7.5,15,30]):
        raise ValueError('Complete frozen two-platform/four-amount RNA protocol required')
    data,source_config,source_done=load_cellbench_cache(plan['cache_directory'],plan['cache_config_sha256'])
    if source_config['author_git_commit']!=plan['source_design']['author_commit']:
        raise ValueError('Protocol must match the verified original CellBench source')
    support_record=None
    if args.representation_cache is not None:
        from emfm.data.cellbench_embedding import load_representation_cache,aggregate_visible_counts
        ids=[tech+':'+r['cell_id'] for tech in plan['platforms'] for r in data[tech]['records']]
        _,vocabularies,_,support_done=load_representation_cache(args.representation_cache,sha256_file(args.protocol),ids)
        for tech in plan['platforms']:
            item=data[tech];vocabulary=vocabularies[tech]
            item['counts']=aggregate_visible_counts(item['counts'],item['gene_ids'],vocabulary)
            item['gene_ids']=vocabulary['symbols']
        support_record={'representation_cache':str(args.representation_cache),
                        'representation_config_sha256':support_done['config_sha256'],
                        'scope':'Exact native-symbol aggregation shared with frozen encoder; all-human results retained separately'}
    output=Path('runs/deconvolution')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    commit=os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    config={'schema_version':1,'commit':commit,'job_id':os.environ['SLURM_JOB_ID'],
            'protocol_path':str(args.protocol),'protocol_sha256':sha256_file(args.protocol),
            'cache_config_sha256':source_done['config_sha256'],'source_audit_job':source_done['job_id'],
            'protocol':plan,'support_control':support_record,'squarem_only':args.squarem_only,'scope':plan['scope']}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    specifications=list(plan['count_solvers'])
    if args.include_squarem:
        optimization_path=Path('configs/cellbench-count-optimization-v1.json')
        optimization=json.loads(optimization_path.read_text())
        config['optimization_control']={'protocol':optimization,'sha256':sha256_file(optimization_path)}
        specifications.append({k:optimization[k] for k in ('key','solver','max_iter','tolerance')})
        (output/'config.json').write_text(json.dumps(config,indent=2))
    if args.squarem_only:
        specifications=[s for s in specifications if s['solver']=='squarem']
    metrics=[];excluded=[];artifacts={}
    for tech in plan['platforms']:
        item=data[tech];counts=item['counts'];records=item['records']
        feature_started=perf_counter();features=log_library_counts(counts) if not args.squarem_only else None
        shared_feature_seconds=perf_counter()-feature_started
        for amount in plan['held_amounts_pg']:
            fold=split_cellbench_records(records,item['fractions'],amount,plan['split'])
            fold_id=tech+'_heldpg_'+str(amount).replace('.','p')
            if not fold['eligible']:
                excluded.append({'fold':fold_id,'reason':'Frozen minimum count requirement not satisfied'});continue
            folder=output/fold_id;folder.mkdir();roles=fold['roles'];nominal=fold['nominal_fractions']
            split={'roles':{k:[records[i]['cell_id'] for i in rows] for k,rows in roles.items()},
                   'source_rows':{k:rows.tolist() for k,rows in roles.items()},'scope':fold['scope']}
            (folder/'split.json').write_text(json.dumps(split,indent=2))
            reference_started=perf_counter()
            profiles=reference_profiles(counts,roles['reference'],fold['pure_components'],plan['reference_profile']['pseudocount_per_gene'])
            reference_seconds=perf_counter()-reference_started
            np.savez_compressed(folder/'reference.npz',profiles=profiles,gene_ids=item['gene_ids'])
            query=roles['evaluation'];calibration=roles['final_calibration']
            predictions={'uniform':np.full((len(query),3),1/3)}
            costs={'uniform':0.0};calibrations={};diagnostics={}
            for specification in specifications:
                key=specification['key'];method_started=perf_counter();weights=[];trace=[]
                all_rows=np.concatenate([calibration,query])
                for row in all_rows:
                    x=counts[row].toarray().ravel()
                    if specification['solver']=='nnls':
                        one_started=perf_counter();values,residual=nnls(profiles,x/x.sum(),maxiter=specification['max_iter'])
                        if values.sum()<=0:raise ValueError('Nonempty NNLS weights required')
                        record={'weights':values/values.sum(),'seconds':perf_counter()-one_started,
                                'residual_l2':float(residual),'converged':True,'iterations':None,'solver':'nnls'}
                    else:
                        record=fit_count_mixture(x,profiles,solver=specification['solver'],
                            max_iter=specification['max_iter'],tol=specification['tolerance'])
                    weights.append(record['weights']);trace.append({'cell_id':records[row]['cell_id'],**record})
                weights=np.asarray(weights);raw=weights[len(calibration):]
                gain=source_yield_calibration(weights[:len(calibration)],nominal[calibration],
                                             plan['source_yield_calibration']['minimum_share_floor'])
                predictions[key+'_raw']=raw
                predictions[key+'_calibrated']=rna_fractions_from_read_weights(raw,gain['relative_source_yields'])
                elapsed=perf_counter()-method_started+reference_seconds
                costs[key+'_raw']=elapsed;costs[key+'_calibrated']=elapsed
                calibrations[key]=gain;diagnostics[key]=trace
            if not args.squarem_only:
                ridge_started=perf_counter();inner=np.concatenate([roles['reference'],roles['inner_calibration']]);validation=roles['validation']
                candidates=fit_ridge_path(features[inner],nominal[inner],plan['supervised_readout']['ridge_alphas'])
                choices=[{'alpha':model['alpha'],'validation_macro_mse':fraction_mse(
                    predict_ridge(features[validation],model),nominal[validation],fold['mix_ids'][validation])} for model in candidates]
                selected=min(choices,key=lambda x:x['validation_macro_mse'])
                final_rows=np.concatenate([roles['reference'],roles['final_calibration']])
                model=fit_ridge_path(features[final_rows],nominal[final_rows],[selected['alpha']])[0]
                predictions['supervised_raw_ridge']=predict_ridge(features[query],model)
                costs['supervised_raw_ridge']=perf_counter()-ridge_started
                np.savez_compressed(folder/'ridge_model.npz',**model)
                (folder/'ridge_selection.json').write_text(json.dumps({'choices':choices,'selected':selected},indent=2))
            (folder/'calibration.json').write_text(json.dumps(calibrations,default=serializable,indent=2))
            (folder/'fit_diagnostics.json').write_text(json.dumps(diagnostics,default=serializable))
            np.savez_compressed(folder/'predictions.npz',**predictions,nominal_fractions=nominal[query],
                raw_source_fractions=item['fractions'][query],cell_ids=np.asarray([records[i]['cell_id'] for i in query]),
                composition_groups=fold['mix_ids'][query])
            for key,predicted in predictions.items():
                row={'fold':fold_id,'platform':tech,'held_amount_pg':amount,'model':key,
                     'nominal_fraction_macro_mse':fraction_mse(predicted,nominal[query],fold['mix_ids'][query]),
                     'evaluation_wells':len(query),'task_seconds_including_calibration':costs[key],
                     'reference_seconds':reference_seconds,'platform_feature_seconds_shared':shared_feature_seconds,
                     'converged_calibration_and_query':
                         all(t['converged'] for t in diagnostics[key.rsplit('_',1)[0]]) if key.rsplit('_',1)[0] in diagnostics else None,
                     'scope':plan['scope']}
                row['nominal_fraction_macro_rmse']=float(np.sqrt(row['nominal_fraction_macro_mse']))
                metrics.append(row)
            for path in folder.iterdir():
                artifacts[path.relative_to(output).as_posix()]={'size':path.stat().st_size,'sha256':sha256_file(path)}
    with (output/'metrics.jsonl').open('w') as handle:
        for row in metrics:handle.write(json.dumps(row)+'\n')
    artifacts['metrics.jsonl']={'size':(output/'metrics.jsonl').stat().st_size,'sha256':sha256_file(output/'metrics.jsonl')}
    try:
        import resource
        peak_rss=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    except ImportError:
        peak_rss=None
    completed={'schema_version':1,'commit':commit,'job_id':os.environ['SLURM_JOB_ID'],
               'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,
               'eligible_folds':len({r['fold'] for r in metrics}),'excluded_folds':excluded,
               'seconds':perf_counter()-started,'seconds_from_main_including_optional_imports':perf_counter()-entry_started,
               'peak_process_rss_bytes_linux':peak_rss,'squarem_only':args.squarem_only,'scope':plan['scope']}
    (output/'completed.json').write_text(json.dumps(completed,indent=2));print(json.dumps(completed),flush=True)


if __name__=='__main__':main()
