"""Optional RNA-sampling context screen with fixed original targets."""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.data.program_benchmark import paired_training_counts,choose_genes,observed_pool
from emfm.evaluation.program_screen.evaluate import write_json,serializable
from emfm.models.shared_program_deconvolution import ProgramReference,PreparedProgramMixture,ProgramFitSettings,fit_program_mixture
from emfm.models.rna_sampling_context import RNASamplingMixture,fit_rna_sampling_mixture
from emfm.models.context_deconvolution import ContextMixture,relative_alignment,fit_context_mixture,fit_flat_reference


def run_rna_sampling_screen(counts,metadata,baseline,plan,frozen,output):
    output=Path(output);fields=baseline['metadata_fields'];cohort=frozen['cohort']
    if any((output/name).exists() for name in ['fit-traces.jsonl','predictions.jsonl','summary.json','cases.json']):raise FileExistsError('Fresh output required; never append a repeated run')
    if len(metadata)!=counts.shape[0] or any(name not in metadata for name in fields.values()):raise ValueError('Original aligned metadata required')
    if any(metadata[fields[name]].isna().any() for name in ('donor','condition')):raise ValueError('Complete original donor/condition required')
    missing=metadata[fields['type']].isna().to_numpy();policy=baseline['missing_type_policy']
    if policy['mode']!='exclude_exact_count' or missing.sum()!=policy['expected_excluded_cells']:raise ValueError('Exact labeled view required')
    counts=counts[~missing];metadata=metadata.loc[~missing].reset_index(drop=True)
    donors,conditions,labels=[metadata[fields[key]].astype(str).to_numpy() for key in ('donor','condition','type')]
    if sorted(set(donors))!=cohort['donors'] or set(conditions)!=set(cohort['condition_order']):raise ValueError('All original donors/conditions required')
    types=cohort['retained_types'];old_cases={r['case_id']:r for r in frozen['cases']}
    old_predictions={(r['case_id'],r['solver']):r for r in frozen['predictions'] if r['method']=='known_condition'}
    settings=ProgramFitSettings(**plan['fit_settings'])
    methods=['uniform','normalized_shared_old','constant_yield','context_yield',*['context_shift_'+str(s) for s in range(1,plan['expected_training_donors'])],'independent_flat']
    old_shared={(r['case_id'],r['solver']):r for r in frozen['coupled_predictions'] if r['method']=='shared_aligned'}
    rows=[];fits=[];cases=[];yield_audits=[];started=perf_counter()
    for donor in cohort['donors']:
        training,audit=paired_training_counts(counts,donors,conditions,labels,held_out=donor,condition_order=cohort['condition_order'],type_order=types)
        genes,_=choose_genes(training,**baseline['gene_selection'])
        if (not np.array_equal(genes,frozen['references'][donor]['selected_gene_positions'])
                or len(audit['training_donors'])!=plan['expected_training_donors']):raise ValueError('Original genes and complete training donors required')
        for state,condition in enumerate(cohort['condition_order']):
            indices=[np.flatnonzero((donors==donor)&(conditions==condition)&(labels==label)) for label in types]
            observed,truth=observed_pool(counts,indices,genes);target=truth['UMI_source_proportions'];case_id=donor+'|'+condition
            old=old_cases[case_id]
            if old['types']!=types or old['observed_UMIs']!=int(observed.sum()) or not np.array_equal(old['UMI_source_proportions'],target):raise ValueError('Original pool and conditional UMI target must replay')
            raw=training[:,state][:,genes,:]+baseline['reference_pseudocount']
            reference=np.transpose(raw/raw.sum(axis=1,keepdims=True),(1,2,0))
            cell_numbers=np.asarray(audit['source_cells'])[:,state,:].T
            raw_yields=raw.sum(axis=1).T/cell_numbers
            donor_scale=np.exp(np.log(raw_yields).mean(axis=0))
            yields=raw_yields/donor_scale[None,:]
            yield_audits.append({'case_id':case_id,'training_donors':audit['training_donors'],
                'source_cells':cell_numbers,'raw_captured_UMIs_per_reference_cell':raw_yields,
                'removed_common_donor_scale':donor_scale,'used_relative_yields':yields,'target_yields_used':False})
            prepared=ContextMixture(observed,reference,[0]*len(types))
            case_rows=[];case_fits=[];lower_bounds=[]
            cases.append({'case_id':case_id,'donor':donor,'condition':condition,'types':types,'UMI_source_truth':target,'cell_count_truth':truth['cell_count_proportions'],
                          'training_donors':audit['training_donors'],'selected_genes':len(genes),'observed_UMIs':int(observed.sum())})
            for method in methods:
                for solver in plan['solvers']:
                    fit_id=case_id+'|'+method+'|'+solver
                    try:
                        if method=='uniform':
                            phi=reference.mean(axis=2)
                            fit=fit_program_mixture(PreparedProgramMixture(observed,ProgramReference(phi,phi)),solver=solver,
                                settings=replace(settings,response_bounds=(0.,0.)),initial_response=0.)
                            original=old_predictions[(case_id,solver)]
                            if (np.max(np.abs(fit['weights']-original['prediction']))>plan['original_replay_weight_tolerance']
                                    or abs(fit['negative_log_score_per_read']-original['negative_log_score_per_read'])>plan['original_replay_objective_tolerance']):raise AssertionError('Original uniform prediction and likelihood must replay')
                        elif method=='normalized_shared_old':
                            fit=fit_context_mixture(prepared,solver=solver,settings=settings)
                            original=old_shared[(case_id,solver)]
                            if (np.max(np.abs(fit['weights']-original['prediction']))>plan['original_replay_weight_tolerance']
                                    or abs(fit['negative_log_score_per_read']-original['negative_log_score_per_read'])>plan['original_replay_objective_tolerance']):raise AssertionError('Original normalized shared fit must replay')
                        elif method=='independent_flat':
                            fit=fit_flat_reference(prepared,solver=solver,settings=settings)
                            lower_bounds.append(fit['free_family_objective_lower_bound_per_read'])
                        else:
                            shift=int(method.removeprefix('context_shift_')) if method.startswith('context_shift_') else 0
                            aligned_yields=np.stack([np.roll(yields[k],shift*k) for k in range(len(types))])
                            if method=='constant_yield':aligned_yields=np.broadcast_to(yields.mean(axis=1,keepdims=True),yields.shape).copy()
                            fit=fit_rna_sampling_mixture(RNASamplingMixture(observed,relative_alignment(reference,shift),aligned_yields),solver=solver,settings=settings,
                                direct_simplex_adapter=plan.get('direct_simplex_adapter',False))
                        prediction=fit['weights'];error=prediction-target
                        cell_prediction=fit.get('conditional_calibrated_cell_fractions')
                        row={'conditional_cell_prediction':cell_prediction,'conditional_cell_RMSE':float(np.sqrt(np.mean((cell_prediction-truth['cell_count_proportions'])**2))) if cell_prediction is not None else None,'prediction':prediction,'RMSE':float(np.sqrt(np.mean(error**2))),'MAE':float(np.mean(np.abs(error))),
                             'negative_log_score_per_read':fit['negative_log_score_per_read'],'seconds':fit['seconds'],
                             'converged':fit['converged'],'status':fit['status']}
                    except (ValueError,FloatingPointError,RuntimeError) as error:
                        fit={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
                        row={'conditional_cell_prediction':None,'conditional_cell_RMSE':None,'prediction':None,'RMSE':None,'MAE':None,'negative_log_score_per_read':None,'seconds':None,'converged':False,'status':'fit_exception'}
                    record={'fit_id':fit_id,'case_id':case_id,'donor':donor,'condition':condition,'method':method,'solver':solver}
                    case_fits.append({**record,**fit});case_rows.append({**record,**row,'UMI_source_truth':target,
                        'target_pure_type_inputs_used_for_fit':False,'target_yields_used':False,'oracle':False})
            bound=max(lower_bounds) if lower_bounds else None
            for fit,row in zip(case_fits,case_rows):
                value=row['negative_log_score_per_read']
                if bound is not None and value is not None and value<bound-1e-9:raise AssertionError('Convex enlarged-family lower bound violated')
                gap=max(0.,value-bound) if value is not None and bound is not None else None
                fit['global_optimization_error_upper_bound_per_read']=gap
                row['global_optimization_error_upper_bound_per_read']=gap
                row['free_family_lower_bound_per_read']=bound
            fits.extend(case_fits);rows.extend(case_rows)
            with (output/'fit-traces.jsonl').open('a') as stream:
                for fit in case_fits:stream.write(json.dumps(fit,default=serializable,allow_nan=False)+'\n')
            with (output/'predictions.jsonl').open('a') as stream:
                for row in case_rows:stream.write(json.dumps(row,default=serializable,allow_nan=False)+'\n')
            print(json.dumps({'case_complete':case_id,'fit_calls':len(fits)}),flush=True)
    if (len(cases),len(fits),len(rows))!=(plan['expected_pools'],plan['expected_fit_calls'],plan['expected_prediction_rows']):raise ValueError('Every frozen pool/method/solver attempt required')
    write_json(output/'cases.json',cases);write_json(output/'yields-audit.json',yield_audits);metrics=[]
    if plan.get('write_exception_report',False):
        write_json(output/'fit-exceptions.json',[{k:r[k] for k in ['fit_id','case_id','method','solver','error']} for r in fits if r['status']=='fit_exception'])
    baseline_mse={(r['case_id'],r['solver']):r['RMSE']**2 for r in rows if r['method']=='uniform' and r['RMSE'] is not None}
    for method in methods:
        for solver in plan['solvers']:
            selected=[r for r in rows if r['method']==method and r['solver']==solver];valid=[r for r in selected if r['prediction'] is not None]
            errors=np.asarray([np.asarray(r['prediction'])-r['UMI_source_truth'] for r in valid]);donor_metrics=[]
            for donor in cohort['donors']:
                subset=[r for r in valid if r['donor']==donor]
                differences=[r['RMSE']**2-baseline_mse[(r['case_id'],solver)] for r in subset if (r['case_id'],solver) in baseline_mse]
                donor_metrics.append({'donor':donor,'feasible_pools':len(subset),'mean_MSE_difference_vs_uniform':float(np.mean(differences)) if differences else None})
            metrics.append({'method':method,'solver':solver,'expected_pools':len(cases),'feasible_predictions':len(valid),
                'converged_pools':sum(r['converged'] for r in selected),'RMSE_all_feasible':float(np.sqrt(np.mean(errors**2))) if len(valid) else None,
                'conditional_cell_RMSE_all_feasible':float(np.sqrt(np.mean([r['conditional_cell_RMSE']**2 for r in valid if r['conditional_cell_RMSE'] is not None]))) if any(r['conditional_cell_RMSE'] is not None for r in valid) else None,
                'per_type_RMSE':dict(zip(types,np.sqrt(np.mean(errors**2,axis=0)).tolist())) if len(valid) else {},
                'median_fit_seconds':float(np.median([r['seconds'] for r in valid])) if valid else None,
                'maximum_optimization_error_upper_bound_per_read':max((r['global_optimization_error_upper_bound_per_read'] for r in valid if r['global_optimization_error_upper_bound_per_read'] is not None),default=None),
                'donors':donor_metrics})
    summary={'scope':plan['scope'],'observed_pools':len(cases),'biological_units':len(cohort['donors']),'actual_fits':len(fits),
             'prediction_rows':len(rows),'methods':methods,'metrics':metrics,'seconds':perf_counter()-started,
             'pure_type_target_information_enters_fit':False,'same_cohort_hypothesis_selection':True,
             'unconditional_cell_number_fraction_claim':False,'conditional_cell_metrics_secondary_only':True,'novel_algorithm_claim':False}
    write_json(output/'summary.json',summary)
    return summary
