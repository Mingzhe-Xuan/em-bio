"""Prospective original six-source feasibility screen for incomplete gate labels."""
import argparse
import json
import os
from pathlib import Path
import shutil
from time import perf_counter


def write(path,value):path.write_text(json.dumps(value,indent=2,default=lambda x:x.tolist()))


def main():
    started=perf_counter();p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=Path('configs/partial-gate-screen-v1.json'))
    p.add_argument('--durable-budget',type=Path,default=Path('configs/durable-output-phase-v1.json'))
    p.add_argument('--run-id',required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real source loading and calibration require Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Safe basename run ID required')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.original_mixture_tasks import original_mixture_tasks
    from emfm.data.partial_gate_task import load_original_read_weights,FAMILIES
    from emfm.data.resource_budget import bounded_output_reservation
    from emfm.data.independent_task import logratio_source_yields
    from emfm.models.partial_gate_calibration import measure_gates,fit_partial_gate_yields
    from emfm.models.count_mixture import rna_fractions_from_read_weights
    from emfm.models.deconvolution_baselines import fraction_mse
    plan=json.loads(args.protocol.read_text());tasks,parent,parent_path,metadata=original_mixture_tasks('gse220605')
    if (plan['schema_version']!=1 or plan['dataset']!='gse220605' or plan['component_order']!=parent['component_order']
            or plan['methods']!=['algebraic','gate-residual'] or len(plan['panels'])!=5
            or len({x['key'] for x in plan['panels']})!=5 or plan['minimum_share']!=1e-8
            or any(not isinstance(x['key'],str) or not x['key'].replace('-','').isalnum() for x in plan['panels'])):
        raise ValueError('Exact frozen six-source partial-assay screen protocol required')
    cache=plan['author_cache'];weights,original,source=load_original_read_weights(cache['directory'],tasks,parent_path,metadata,
        cache['config_sha256'],cache['source_manifest'],len(parent['component_order']))
    budget=bounded_output_reservation(json.loads(args.durable_budget.read_text()),'partial-gate-screen',16*1024**2,shutil.disk_usage('.').free)
    output=Path('runs/partial-gate-screen')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'dataset':'gse220605',
            'protocol':plan,'protocol_sha256':sha256_file(args.protocol),'parent_protocol_sha256':sha256_file(parent_path),
            'author_read_cache':source,'durable_output_budget':budget,'durable_budget_sha256':sha256_file(args.durable_budget),
            'timing_scope':'Source-cache verification and all fixed calibration panels; excludes original author-R/count fitting',
            'scope':'Feasibility of observed-only partial gate calibration on already measured mixtures; no new biological samples, FM weak-label comparison, clinical gate certification or novel algorithm claim'}
    write(output/'config.json',config);metrics=[]
    for task in tasks:
        folder=output/task['fold'];folder.mkdir();ids=task['ids'];cal=task['calibration'];query=task['evaluation']
        labels=task['labels'];groups=task['groups'];query_ids=ids[query]
        write(folder/'split.json',{'reference':ids[task['reference']],'calibration':ids[cal],'query':query_ids})
        for family in FAMILIES:
            q=np.asarray([weights[family][str(i)] for i in ids[cal]]);test=np.asarray([weights[family][str(i)] for i in query_ids])
            full=logratio_source_yields(q,labels[cal],groups[cal],plan['minimum_share'])
            full_prediction=rna_fractions_from_read_weights(test,full['relative_source_yields'])
            np.testing.assert_allclose(full_prediction,original[task['fold']][family],atol=1e-10,rtol=1e-10)
            for method,prediction in (('uncalibrated-read',test),('original-full-label-calibration',full_prediction)):
                metrics.append({'fold':task['fold'],'family':family,'panel':'baseline','method':method,'fit_failed':False,
                    'nominal_fraction_macro_mse':fraction_mse(prediction,labels[query],groups[query]),'checkpoint_replay_verified':True})
            for panel in plan['panels']:
                values,seen=measure_gates(labels[cal],panel['gates']);stem=family+'__'+panel['key']
                np.savez_compressed(folder/(stem+'__observed.npz'),sample_ids=ids[cal],gate_values=values,observed=seen,read_fractions=q,composition_groups=groups[cal])
                for method in plan['methods']:
                    name=stem+'__'+method;row={'fold':task['fold'],'family':family,'panel':panel['key'],'method':method,
                        'observed_scalar_readouts':int(seen.sum()),'technical_calibration_libraries':len(cal),
                        'distinct_calibration_recipes':len(np.unique(groups[cal]))}
                    try:
                        fit=fit_partial_gate_yields(q,values,seen,panel['gates'],groups[cal],method=method,floor=plan['minimum_share'])
                        prediction=rna_fractions_from_read_weights(test,fit['relative_source_yields']);write(folder/(name+'.json'),fit)
                        restored=json.loads((folder/(name+'.json')).read_text())
                        np.testing.assert_allclose(rna_fractions_from_read_weights(test,restored['relative_source_yields']),prediction,atol=1e-10,rtol=1e-10)
                        row.update(fit_failed=False,nominal_fraction_macro_mse=fraction_mse(prediction,labels[query],groups[query]),
                                   checkpoint_replay_verified=True,identifiability_status=fit['identifiability_status'],
                                   exact_positive_ray_certificate=fit['exact_positive_ray_certificate'])
                    except (ValueError,RuntimeError) as error:
                        row.update(fit_failed=True,failure=str(error),nominal_fraction_macro_mse=None,checkpoint_replay_verified=False)
                        prediction=np.full((len(query),len(parent['component_order'])),np.nan)
                    np.savez_compressed(folder/(name+'.npz'),sample_ids=query_ids,predictions=prediction,
                                        nominal_fractions=labels[query],composition_groups=groups[query])
                    metrics.append(row)
        print('completed_partial_gate_fold='+task['fold'],flush=True)
    write(output/'metrics.json',metrics);grouped={}
    for row in metrics:grouped.setdefault((row['family'],row['panel'],row['method']),[]).append(row)
    summary=[]
    for key,rows in grouped.items():
        if len(rows)!=6:raise ValueError('Every fixed method must retain all six outer folds')
        failures=sum(r['fit_failed'] for r in rows)
        summary.append({'family':key[0],'panel':key[1],'method':key[2],'folds':6,'failed_folds':failures,
                        'macro_rmse':None if failures else float(np.sqrt(np.mean([r['nominal_fraction_macro_mse'] for r in rows])))})
    write(output/'summary.json',summary)
    done={**config,'config_sha256':sha256_file(output/'config.json'),'eligible_folds':6,'metrics':len(metrics),
          'original_full_calibration_replay_verified':True,'seconds':perf_counter()-started,
          'artifacts':{f.relative_to(output).as_posix():{'size':f.stat().st_size,'sha256':sha256_file(f)} for f in output.rglob('*') if f.is_file() and f.name!='config.json'}}
    write(output/'completed.json',done);print(json.dumps({'completed':str(output),'metrics':len(metrics)}),flush=True)


if __name__=='__main__':main()
