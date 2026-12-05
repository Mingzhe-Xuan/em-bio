"""Slurm-only real released-count forecasts and known-mask ablations."""
import argparse
from collections import Counter
import gzip
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('configs/lineage-observed-study-v1.json'))
    parser.add_argument('--inputs',type=Path,required=True);parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--run-id',required=True);parser.add_argument('--expected-source',required=True);args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):parser.error('Actual observed-count study requires Slurm')
    if args.expected_source!=os.environ['EMFM_JOB_SOURCE_COMMIT']:raise ValueError('Exact submitted source required')
    import numpy as np
    from common import load_role,augmentation,predictive_metrics,macro_validation,select_components
    from emfm.models.lineage_observed_mixture import ObservedModelSettings,ObservedFitSettings,PreparedObserved,initial_parameters,fit_mixture,predictive
    from emfm.models.lineage_observed_mixture.regression import RegressionSettings,fit_regression,predictive_regression
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started=perf_counter();plan=json.loads(args.plan.read_text(encoding='utf-8'))
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'lineage-observed-study',args.run_id,
        estimated_output_bytes=96*1024**2,scratch_bytes=128*1024**2)
    if args.inputs.is_symlink() or not args.inputs.resolve().is_relative_to(args.storage_root.resolve()/'runs/lineage-predictive-audit'):
        raise ValueError('Owned exact previously adopted predictive audit required')
    manifest=args.inputs/'completed.json'
    if sha256_file(manifest)!=plan['input_manifest_sha256']:raise ValueError('Pinned adopted input manifest required')
    complete=json.loads(manifest.read_text())
    if not complete['complete'] or complete['source_commit']!=plan['expected_input_source'] or complete['protocol_sha256']!=plan['expected_input_protocol_sha256']:
        raise ValueError('Exact source/protocol lineage required')
    assets={}
    for name,info in complete['artifacts'].items():
        if Path(name).name!=name:raise ValueError('Literal input artifact names required')
        path=args.inputs/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=info['size'] or sha256_file(path)!=info['sha256']:
            raise ValueError('Complete input artifact SHA/size mismatch')
        assets[name]=info
    input_protocol=complete['protocol']
    if input_protocol['keep_probabilities']!=plan['keep_probabilities'] or input_protocol['mask_replicates']!=plan['mask_replicates'] or input_protocol['minimum_observed_early']!=plan['model_settings']['minimum_early_count']:
        raise ValueError('Inherited masks/eligibility must match fixed study protocol')
    record={'source_commit':args.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'protocol':plan,
        'protocol_sha256':sha256_file(args.plan),'storage':storage,'versions':{p:version(p) for p in ('numpy','scipy')},
        'RNA_read':False,'foundation_model_comparison':False,'method_novelty_established':False,'physical_rates_identified':False}
    (output/'config.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    (output/'input-artifacts.json').write_text(json.dumps(assets,indent=2))
    fit_settings=ObservedFitSettings(**plan['fit_settings']).validate();regression_settings=RegressionSettings(**plan['regression_settings']).validate()
    attempts=[];prediction_rows=[];selected_rows=[];task_records=[];selections=[]
    groups_per_role=1+(len(plan['keep_probabilities'])-1)*plan['mask_replicates']
    with (output/'attempts.jsonl').open('w') as attempt_stream,(output/'predictions.jsonl').open('w') as prediction_stream:
        for task_id in plan['task_ids']:
            if Path(task_id).name!=task_id:raise ValueError('Literal task id required')
            path=args.inputs/(task_id+'.npz');tick=perf_counter();training=load_role(path,'train',plan)
            augmented,augmentation_info=augmentation(training,plan);preparation_seconds=perf_counter()-tick;fits=[]
            for k in plan['components']:
                model=ObservedModelSettings(components=k,**plan['model_settings']).validate()
                prepared=PreparedObserved(training['source_early'],training['source_late'],settings=model)
                initial=initial_parameters(prepared,fit_settings.start_seeds)
                for optimizer in plan['optimizers']:
                    fit_id='mixture-'+optimizer+'-K'+str(k);tick=perf_counter()
                    answer=fit_mixture(prepared,optimizer=optimizer,settings=fit_settings,starts=initial)
                    fits.append({'fit_id':fit_id,'family':'mixture','optimizer':optimizer,'components':k,
                        'model':model,'answer':answer,'fit_seconds':perf_counter()-tick})
            for kind in plan['regression_kinds']:
                tick=perf_counter();answer=fit_regression(*augmented,kind=kind,settings=regression_settings,
                    minimum=plan['model_settings']['minimum_early_count'])
                fits.append({'fit_id':'augmented-'+kind,'family':'regression','kind':kind,'components':None,
                    'answer':answer,'fit_seconds':perf_counter()-tick})
            for fit in fits:
                artifact=task_id+'--'+fit['fit_id']+'-fit.json.gz'
                with gzip.open(output/artifact,'wt',encoding='utf-8') as stream:json.dump(fit['answer'],stream,allow_nan=False)
                answer=fit['answer'];attempt={'task_id':task_id,'fit_id':fit['fit_id'],'family':fit['family'],
                    'components':fit['components'],'status':answer['status'],'fit_valid':answer['theta'] is not None,
                    'fit_seconds':fit['fit_seconds'],'fit_artifact':artifact,'start_attempts':len(answer['starts']),
                    'source_training_barcode_rows':len(training['source_early'])}
                attempts.append(attempt);attempt_stream.write(json.dumps(attempt)+'\n');attempt_stream.flush()
                print(json.dumps(attempt),flush=True)
            points={}

            def score_role(role_data):
                rows=[]
                for fit in fits:
                    answer=fit['answer'];fit_valid=answer['theta'] is not None
                    theta=answer['theta'] if fit_valid else answer.get('best_candidate',{}).get('theta')
                    modes=plan['prediction_modes'] if fit['family']=='mixture' else ['augmented']
                    for mode in modes:
                        for group in role_data['groups']:
                            row={'task_id':task_id,'role':role_data['role'],'fit_id':fit['fit_id'],
                                'family':fit['family'],'components':fit['components'],'mode':mode,
                                'keep_probability':group['keep_probability'],'replicate':group['replicate'],
                                'fit_valid':fit_valid,'fit_status':answer['status'],
                                'prediction_kind':'valid_fit' if fit_valid else 'failed_fit_candidate',
                                'fit_seconds':fit['fit_seconds']}
                            if theta is None or not len(group['early']):
                                row.update(status='fit_unavailable' if theta is None else 'empty_eligible_cohort',
                                    n=len(group['early']),nll=None,prediction_seconds=0.)
                            else:
                                tick=perf_counter()
                                if fit['family']=='mixture':
                                    prediction=predictive(theta,group['early'],group['late'],group['keep_probability'],settings=fit['model'],mode=mode)
                                else:
                                    prediction=predictive_regression(theta,group['early'],group['late'],group['keep_probability'],
                                        kind=fit['kind'],settings=regression_settings,minimum=plan['model_settings']['minimum_early_count'])
                                row.update(predictive_metrics(prediction,group['late']),prediction_seconds=perf_counter()-tick)
                                if plan['save_point_predictions'] and row['status']=='ok_prediction':
                                    key='g'+str(len(rows)+(0 if role_data['role']=='validation' else 100000)).zfill(6)
                                    row['point_key']=key
                                    for suffix,value in [('clone_columns',group['clone_columns']),('early',group['early']),('late',group['late']),
                                        ('log_probability',prediction['log_probability']),('late_zero_probability',prediction['late_zero_probability']),('mean',prediction['mean'])]:
                                        points[key+'_'+suffix]=value
                            rows.append(row);prediction_rows.append(row);prediction_stream.write(json.dumps(row,allow_nan=False)+'\n')
                prediction_stream.flush();return rows

            validation=load_role(path,'validation',plan);validation_rows=score_role(validation);chosen={};candidate_table=[]
            for optimizer in plan['optimizers']:
                candidates=[]
                for k in plan['components']:
                    values=[row for row in validation_rows if row['fit_id']=='mixture-'+optimizer+'-K'+str(k) and row['mode']=='transport']
                    candidates.append({'components':k,'fit_valid':all(row['fit_valid'] for row in values),
                        'validation_macro_nll':macro_validation(values,plan)})
                chosen[optimizer]=select_components(candidates);candidate_table.append({'optimizer':optimizer,'candidates':candidates,'selected_components':chosen[optimizer]})
            selection={'task_id':task_id,'validation_only':True,'chosen':chosen,'candidates':candidate_table,
                'same_selected_fit_for_ignore_retention':True,'test_labels_used_for_selection':False}
            (output/(task_id+'-selection.json')).write_text(json.dumps(selection,indent=2,allow_nan=False));selections.append(selection)
            # Selection is written before requesting the held-out role.
            testing=load_role(path,'test',plan);test_rows=score_role(testing)
            lookup={(row['fit_id'],row['mode'],row['keep_probability'],row['replicate']):row for row in test_rows}
            methods=[('mixture-'+optimizer+'-'+mode,'mixture-'+optimizer+'-K'+str(chosen[optimizer]),mode)
                for optimizer in plan['optimizers'] for mode in plan['prediction_modes']]
            methods += [('augmented-'+kind,'augmented-'+kind,'augmented') for kind in plan['regression_kinds']]
            for method,fit_id,mode in methods:
                for group in testing['groups']:
                    key=(fit_id,mode,group['keep_probability'],group['replicate'])
                    row=lookup.get(key,{'task_id':task_id,'status':'no_valid_validation_selected_fit','fit_valid':False,
                        'nll':None,'n':len(group['early']),'keep_probability':group['keep_probability'],'replicate':group['replicate']})
                    selected_rows.append({**row,'method':method})
            if plan['save_point_predictions']:np.savez_compressed(output/(task_id+'-predictions.npz'),**points)
            task_records.append({'task_id':task_id,'preparation_seconds':preparation_seconds,'augmentation':augmentation_info,
                'source_train_clones':len(training['source_early']),'source_validation_clones':len(validation['source_early']),
                'source_test_clones':len(testing['source_early']),'groups_per_role':groups_per_role})
    actual_starts=sum(row['start_attempts'] for row in attempts)
    if len(attempts)!=plan['planned_fit_calls'] or actual_starts!=plan['planned_start_attempts'] or len(prediction_rows)!=plan['planned_prediction_group_rows']:
        raise ValueError('Every predeclared fit/start/prediction-group denominator required')
    if len(selected_rows)!=len(plan['task_ids'])*(len(plan['optimizers'])*len(plan['prediction_modes'])+len(plan['regression_kinds']))*groups_per_role:
        raise ValueError('Every selected-method test group required')
    with (output/'selected-test.jsonl').open('w') as stream:
        for row in selected_rows:stream.write(json.dumps(row,allow_nan=False)+'\n')
    level_summary=[]
    for task_id in plan['task_ids']:
        for method in dict.fromkeys(row['method'] for row in selected_rows):
            for keep in plan['keep_probabilities']:
                rows=[row for row in selected_rows if row['task_id']==task_id and row['method']==method and row['keep_probability']==keep]
                valid=[row for row in rows if row['fit_valid'] and row['status']=='ok_prediction']
                level_summary.append({'task_id':task_id,'method':method,'keep_probability':keep,'groups':len(rows),'valid_groups':len(valid),
                    'n_per_group':[row['n'] for row in rows],'mean_nll':float(np.mean([row['nll'] for row in valid])) if len(valid)==len(rows) else None,
                    'mean_zero_brier':float(np.mean([row['zero_brier'] for row in valid])) if len(valid)==len(rows) else None})
    (output/'tasks.json').write_text(json.dumps(task_records,indent=2,allow_nan=False))
    (output/'summary.json').write_text(json.dumps({'fit_calls':len(attempts),'start_attempts':actual_starts,
        'prediction_group_rows':len(prediction_rows),'selected_test_groups':len(selected_rows),
        'fit_statuses':dict(Counter(row['status'] for row in attempts)),
        'selected_components':selections,'level_results':level_summary,'foundation_model_comparison':False,
        'method_novelty_established':False},indent=2,allow_nan=False))
    complete={**record,'complete':True,'seconds':perf_counter()-started,'fit_calls':len(attempts),'start_attempts':actual_starts,
        'artifacts':{p.name:{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(complete,indent=2,allow_nan=False))
    print(json.dumps({'complete':True,'output':str(output),'fit_calls':len(attempts),'start_attempts':actual_starts,'seconds':complete['seconds']}),flush=True)


if __name__=='__main__':main()
