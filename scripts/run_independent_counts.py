"""Frozen six-source independent cell-fraction count and generic raw-readout comparison."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    entry=perf_counter();p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=Path('configs/independent-cellmix-v1.json'))
    p.add_argument('--run-id',required=True)
    p.add_argument('--representation-cache',type=Path,help='Optional exact native visible-count control')
    p.add_argument('--squarem-only',action='store_true',help='Measure only accelerated EM with the unchanged six-fold calibration task')
    args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real independent fitting requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    import numpy as np
    from scipy.optimize import nnls
    from emfm.data.download import sha256_file
    from emfm.data.independent_task import load_independent_cache,generic_reference_profiles,logratio_source_yields,nested_composition_roles
    from emfm.models.count_mixture import fit_count_mixture,rna_fractions_from_read_weights
    from emfm.models.deconvolution_baselines import log_library_counts,fraction_mse
    from emfm.models.composition_readout import fit_composition_readout
    plan=json.loads(args.protocol.read_text());data,folds,source=load_independent_cache(plan)
    output=Path('runs/independent-comparison')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sha256_file(args.protocol),
            'protocol':plan,'source_config_sha256':source['config_sha256'],'squarem_only':args.squarem_only,'scope':plan['scope']}
    if args.representation_cache is not None:
        from emfm.data.independent_embedding import load_independent_representation
        from emfm.data.cellbench_embedding import aggregate_visible_counts
        _,vocabulary,_,rep_done=load_independent_representation(args.representation_cache,sha256_file(args.protocol),data['sample_ids'])
        data['values']=aggregate_visible_counts(data['values'],data['gene_ids'],vocabulary).toarray()
        data['gene_ids']=vocabulary['symbols']
        config['support_control']={'representation_cache':str(args.representation_cache),'representation_config_sha256':rep_done['config_sha256'],
            'scope':'Exact native vocabulary before per-sample token selection; not equal final token information'}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    x=data['values'];labels=data['labels'];groups=data['groups'];components=len(plan['component_order'])
    reference=folds[plan['mixtures'][0]]['reference'];mixed=np.flatnonzero(data['pure_components']<0)
    for fold in folds.values():
        np.testing.assert_array_equal(fold['reference'],reference);nested_composition_roles(fold,groups)
    reference_started=perf_counter();profiles=generic_reference_profiles(x,reference,data['pure_components'],components,plan['reference_pseudocount'])
    reference_seconds=perf_counter()-reference_started
    np.savez_compressed(output/'reference.npz',profiles=profiles,gene_ids=data['gene_ids'])
    weights={};diagnostics={};costs={}
    for solver in (['squarem'] if args.squarem_only else plan['count_solvers']):
        started=perf_counter();q=np.zeros((len(x),components));trace=[]
        for row in mixed:
            if solver=='nnls':
                w,residual=nnls(profiles,x[row]/x[row].sum(),maxiter=plan['count_max_iter'])
                if w.sum()<=0:raise ValueError('Nonempty independent NNLS weights required')
                r={'weights':w/w.sum(),'converged':True,'solver':'nnls','residual_l2':float(residual)}
            else:r=fit_count_mixture(x[row],profiles,solver=solver,max_iter=plan['count_max_iter'],tol=plan['count_tolerance'])
            q[row]=r['weights'];trace.append({'sample_id':str(data['sample_ids'][row]),**r})
        weights[solver]=q;diagnostics[solver]=trace;costs[solver]=perf_counter()-started+reference_seconds
    metrics=[];artifacts={};features=log_library_counts(x) if not args.squarem_only else None
    serialize=lambda v:v.tolist() if hasattr(v,'tolist') else v
    for mixture in plan['mixtures']:
        fold=folds[mixture];cal=fold['training_mixture'];query=fold['evaluation'];folder=output/mixture;folder.mkdir()
        predictions={'uniform':np.full((len(query),components),1/components)};gains={}
        if not args.squarem_only:predictions['training_mixture_mean']=np.tile(labels[cal].mean(axis=0),(len(query),1))
        for solver,q in weights.items():
            gain=logratio_source_yields(q[cal],labels[cal],groups[cal],plan['calibration']['minimum_share'])
            gains[solver]=gain;predictions[solver+'_raw']=q[query]
            predictions[solver+'_cell_calibrated']=rna_fractions_from_read_weights(q[query],gain['relative_source_yields'])
        readout_seconds=None
        if not args.squarem_only:
            started=perf_counter();predicted,model,selection=fit_composition_readout(features,labels,fold,groups,plan)
            predictions['raw_all_nested_readout']=predicted;readout_seconds=perf_counter()-started
            np.savez_compressed(folder/'raw_readout_model.npz',**model)
            (folder/'selection.json').write_text(json.dumps(selection,indent=2))
        (folder/'calibration.json').write_text(json.dumps(gains,default=serialize,indent=2))
        (folder/'split.json').write_text(json.dumps({k:data['sample_ids'][v].tolist() for k,v in fold.items()},indent=2))
        np.savez_compressed(folder/'predictions.npz',**predictions,nominal_fractions=labels[query],cell_ids=data['sample_ids'][query],composition_groups=groups[query])
        for name,predicted in predictions.items():
            mse=fraction_mse(predicted,labels[query],groups[query]);solver=name.split('_',1)[0]
            metrics.append({'fold':mixture,'model':name,'nominal_fraction_macro_mse':mse,'nominal_fraction_macro_rmse':float(np.sqrt(mse)),
                'component_mse':np.mean((predicted-labels[query])**2,axis=0).tolist(),
                'shared_solver_seconds_once_all18':costs.get(solver),'readout_fold_seconds':readout_seconds if name=='raw_all_nested_readout' else None,
                'all_count_fits_converged':all(r['converged'] for r in diagnostics[solver]) if solver in diagnostics else None,'scope':plan['scope']})
    (output/'fit_diagnostics.json').write_text(json.dumps(diagnostics,default=serialize))
    with (output/'metrics.jsonl').open('w') as f:
        for r in metrics:f.write(json.dumps(r)+'\n')
    for file in output.rglob('*'):
        if file.is_file() and file.name!='config.json':artifacts[file.relative_to(output).as_posix()]={'size':file.stat().st_size,'sha256':sha256_file(file)}
    try:
        import resource
        peak_rss=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    except ImportError:peak_rss=None
    result={**config,'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'eligible_folds':len(folds),
            'seconds_from_main':perf_counter()-entry,'count_solver_seconds_once':costs,
            'peak_process_rss_bytes_linux':peak_rss,
            'cost_scope':('Only accelerated EM, source integrity/reference construction and the unchanged six-fold calibration/evaluation task' if args.squarem_only else
                          'Full comparison includes all solvers/raw readout; individual cached solver costs are not separate cold-pipeline measurements')}
    (output/'completed.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
