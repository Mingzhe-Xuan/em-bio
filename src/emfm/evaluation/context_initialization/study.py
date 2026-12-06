"""Preregistered multi-start numerical control; biological models stay fixed."""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.data.program_benchmark import paired_training_counts,choose_genes,observed_pool
from emfm.evaluation.program_screen.evaluate import write_json,serializable
from emfm.models.shared_program_deconvolution import ProgramReference,PreparedProgramMixture,ProgramFitSettings,fit_program_mixture
from emfm.models.rna_sampling_context import RNASamplingMixture,fit_rna_sampling_mixture
from .core import build_starts,best_likelihood,initial_candidate


def run_initialization_study(counts,metadata,baseline,plan,frozen,output):
    output=Path(output);fields=baseline['metadata_fields'];cohort=frozen['cohort']
    if any((output/name).exists() for name in ['fit-traces.jsonl','predictions.jsonl','initial-points.jsonl','summary.json']):raise FileExistsError('Fresh diagnostic output required')
    if len(metadata)!=counts.shape[0] or any(name not in metadata for name in fields.values()):raise ValueError('Original aligned metadata required')
    if any(metadata[fields[key]].isna().any() for key in ['donor','condition']):raise ValueError('Complete donor/condition required')
    missing=metadata[fields['type']].isna().to_numpy();policy=baseline['missing_type_policy']
    if policy['mode']!='exclude_exact_count' or missing.sum()!=policy['expected_excluded_cells']:raise ValueError('Exact original labeled view required')
    counts=counts[~missing];metadata=metadata.loc[~missing].reset_index(drop=True)
    donors,conditions,labels=[metadata[fields[key]].astype(str).to_numpy() for key in ['donor','condition','type']]
    if sorted(set(donors))!=cohort['donors'] or set(conditions)!=set(cohort['condition_order']):raise ValueError('All original donor/condition units required')
    types=cohort['retained_types'];original_cases={r['case_id']:r for r in frozen['cases']}
    sampling_cases={r['case_id']:r for r in frozen['sampling_cases']};regression_cases={r['case_id']:r for r in frozen['regression_cases']}
    coupled_cases={r['case_id']:r for r in frozen['coupled_cases']}
    parents=frozen['sampling_fits']
    if len(parents)!=plan['expected_parent_fit_calls'] or len({r['fit_id'] for r in parents})!=len(parents):raise ValueError('Complete unique parent fit denominator required')
    if len(frozen['regression_fits'])!=plan['expected_regression_fit_calls']:raise ValueError('Complete numerical regression parent required')
    settings=ProgramFitSettings(**plan['fit_settings']);fits=[];initials=[];rows=[];replays=[];cases=[];imported=[]
    started=perf_counter()
    with (output/'fit-traces.jsonl').open('x') as trace,(output/'initial-points.jsonl').open('x') as initial_stream,(output/'predictions.jsonl').open('x') as prediction_stream:
        def attempt(info,callback):
            before=perf_counter()
            try:fit=callback()
            except (ValueError,FloatingPointError,RuntimeError) as error:
                fit={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
            record={**info,**fit,'attempt_wall_seconds':perf_counter()-before}
            fits.append(record);trace.write(json.dumps(record,default=serializable,allow_nan=False)+'\n');trace.flush()
            return record
        def prediction(candidate,info,truth,lower_bound):
            valid=candidate is not None and candidate.get('weights') is not None
            value=candidate['negative_log_score_per_read'] if valid else None
            if valid and value<lower_bound-1e-9:raise AssertionError('Imported free-family supporting bound violated')
            error=np.asarray(candidate['weights'])-truth if valid else None
            row={**info,'prediction':candidate['weights'] if valid else None,'UMI_source_truth':truth,
                 'negative_log_score_per_read':value,'RMSE':float(np.sqrt(np.mean(error**2))) if valid else None,
                 'converged':bool(candidate['converged']) if candidate else False,
                 'status':candidate['status'] if candidate else 'fit_exception',
                 'global_optimization_error_upper_bound_per_read':max(0.,value-lower_bound) if valid else None,
                 'free_family_lower_bound_per_read':lower_bound,'selection_uses_target_truth':False}
            rows.append(row);prediction_stream.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');prediction_stream.flush()
            return row
        for donor in cohort['donors']:
            training,audit=paired_training_counts(counts,donors,conditions,labels,held_out=donor,condition_order=cohort['condition_order'],type_order=types)
            genes,_=choose_genes(training,**baseline['gene_selection'])
            if not np.array_equal(genes,frozen['references'][donor]['selected_gene_positions']) or len(audit['training_donors'])!=plan['expected_training_donors']:raise ValueError('Original genes/training donors must replay')
            for state,condition in enumerate(cohort['condition_order']):
                case_id=donor+'|'+condition;before_case=perf_counter()
                indices=[np.flatnonzero((donors==donor)&(conditions==condition)&(labels==label)) for label in types]
                observed,truth_info=observed_pool(counts,indices,genes);truth=truth_info['UMI_source_proportions']
                for old,key in [(original_cases[case_id],'UMI_source_proportions'),(coupled_cases[case_id],'UMI_source_truth'),(sampling_cases[case_id],'UMI_source_truth'),(regression_cases[case_id],'UMI_source_truth')]:
                    if old['types']!=types or old['observed_UMIs']!=int(observed.sum()) or not np.array_equal(old[key],truth):raise ValueError('Every original pool/target must replay')
                raw=training[:,state][:,genes,:]+baseline['reference_pseudocount'];reference=np.transpose(raw/raw.sum(axis=1,keepdims=True),(1,2,0))
                raw_yields=raw.sum(axis=1).T/np.asarray(audit['source_cells'])[:,state,:].T
                yields=raw_yields/np.exp(np.log(raw_yields).mean(axis=0))[None,:]
                parent_case=[r for r in parents if r['case_id']==case_id]
                inherited=[r for r in parent_case if r['method'] in ('normalized_shared_old','independent_flat')]
                if {(r['method'],r['solver']) for r in inherited}!={(m,s) for m in ('normalized_shared_old','independent_flat') for s in plan['solvers']} or len(inherited)!=4:raise ValueError('Exactly four imported seed fits per pool required')
                imported.extend({'fit_id':r['fit_id'],'seconds':r['seconds'],'converged':r['converged']} for r in inherited)
                bounds=[r['free_family_objective_lower_bound_per_read'] for r in inherited if r['method']=='independent_flat' and 'free_family_objective_lower_bound_per_read' in r]
                if not bounds or not np.isfinite(bounds).all():raise ValueError('Feasible parent convex lower bound required')
                lower_bound=max(bounds);single=[]
                for template in range(plan['expected_training_donors']):
                    info={'fit_id':case_id+'|single_template|'+str(template),'case_id':case_id,'role':'single_template_seed','template_index':template,'solver':'direct'}
                    phi=reference[:,:,template]
                    single.append(attempt(info,lambda phi=phi:fit_program_mixture(PreparedProgramMixture(observed,ProgramReference(phi,phi)),solver='direct',settings=replace(settings,response_bounds=(0.,0.)),initial_response=0.)))
                for method in plan['methods']:
                    used_yields=np.broadcast_to(yields.mean(axis=1,keepdims=True),yields.shape).copy() if method=='constant_yield' else yields
                    prepared=RNASamplingMixture(observed,reference,used_yields)
                    old=next(r for r in parent_case if r['method']==method and r['solver']=='direct')
                    legacy=attempt({'fit_id':case_id+'|'+method+'|strict_legacy','case_id':case_id,'method':method,'role':'strict_legacy_replay','solver':'direct'},
                        lambda:fit_rna_sampling_mixture(prepared,solver='direct',settings=settings))
                    if 'weights' not in legacy or 'weights' not in old:raise AssertionError('Previously feasible strict baseline must remain feasible')
                    replay_weight=float(np.max(np.abs(legacy['weights']-old['weights'])))
                    replay_objective=abs(legacy['negative_log_score_per_read']-old['negative_log_score_per_read'])
                    if replay_weight>plan['original_replay_weight_tolerance'] or replay_objective>plan['original_replay_objective_tolerance']:raise AssertionError('Strict legacy weights/likelihood must replay')
                    replays.append({'case_id':case_id,'method':method,'solver':'direct','replay_role':'strict_legacy','available':True,'maximum_weight_gap':replay_weight,'objective_gap':replay_objective})
                    seeds=build_starts(used_yields,parent_case,single,floor=plan['positive_floor'],single_other_mass=plan['single_other_mass'])
                    if [s['name'] for s in seeds]!=plan['starts']:raise ValueError('Exact prespecified four start names required')
                    candidates={solver:[] for solver in plan['solvers']}
                    for start in seeds:
                        initial={**initial_candidate(prepared,start,settings),'candidate_id':case_id+'|'+method+'|'+start['name']+'|initial',
                            'case_id':case_id,'method':method,'start':start['name'],'source_fit_id':start['source_fit_id']}
                        initials.append(initial);initial_stream.write(json.dumps(initial,default=serializable,allow_nan=False)+'\n');initial_stream.flush()
                        for solver in plan['solvers']:
                            candidates[solver].append(initial)
                            info={'fit_id':case_id+'|'+method+'|'+start['name']+'|'+solver,'case_id':case_id,'method':method,'start':start['name'],'solver':solver,'role':'main'}
                            fitted=attempt(info,lambda solver=solver,start=start:fit_rna_sampling_mixture(prepared,solver=solver,settings=settings,
                                initial_weights=start['weights'],initial_context=start['context'],direct_simplex_adapter=solver=='direct'))
                            candidate={**fitted,'candidate_id':fitted['fit_id'],'kind':'fit'}
                            candidates[solver].append(candidate)
                            prediction(candidate,{**info,'prediction_role':'main','donor':donor,'condition':condition},truth,lower_bound)
                            if start['name']=='uniform':
                                source=parent_case if solver=='em' else [r for r in frozen['regression_fits'] if r['case_id']==case_id]
                                prior=next(r for r in source if r['method']==method and r['solver']==solver)
                                available='weights' in fitted
                                replay_weight=float(np.max(np.abs(fitted['weights']-prior['weights']))) if available else None
                                replay_objective=abs(fitted['negative_log_score_per_read']-prior['negative_log_score_per_read']) if available else None
                                replays.append({'case_id':case_id,'method':method,'solver':solver,'replay_role':'uniform_main','available':available,'maximum_weight_gap':replay_weight,'objective_gap':replay_objective})
                                if available and (replay_weight>plan['original_replay_weight_tolerance'] or replay_objective>plan['original_replay_objective_tolerance']):raise AssertionError('Uniform GEM/direct must replay its frozen parent')
                    for solver in plan['solvers']:
                        chosen=best_likelihood(candidates[solver]);assert chosen is not None
                        prediction(chosen,{'case_id':case_id,'method':method,'solver':solver,'prediction_role':'selected','donor':donor,'condition':condition,
                            'selected_candidate_id':chosen['candidate_id'],'selected_kind':chosen['kind'],'selected_start':chosen['start'],
                            'total_solver_attempt_seconds':sum(r['attempt_wall_seconds'] for r in fits if r['case_id']==case_id and r.get('method')==method and r['role']=='main' and r['solver']==solver)},truth,lower_bound)
                cases.append({'case_id':case_id,'donor':donor,'condition':condition,'types':types,'observed_UMIs':int(observed.sum()),'UMI_source_truth':truth,
                    'case_seconds':perf_counter()-before_case,'training_donors':audit['training_donors']})
                print(json.dumps({'case_complete':case_id,'fit_calls':len(fits),'initial_points':len(initials),'prediction_rows':len(rows)}),flush=True)
    roles={role:sum(r['role']==role for r in fits) for role in ['single_template_seed','main','strict_legacy_replay']}
    if (len(cases),len(fits),len(initials),len(rows),len(imported))!=(plan['expected_pools'],plan['expected_fit_calls'],plan['expected_initial_points'],plan['expected_prediction_rows'],plan['expected_imported_fits']):raise ValueError('Complete frozen fitting/initial/prediction/import denominators required')
    if roles!=plan['expected_fit_roles']:raise ValueError('Exact seed/main/legacy fitting roles required')
    if len({r['fit_id'] for r in fits})!=len(fits):raise ValueError('Unique attempted fit identities required')
    write_json(output/'cases.json',cases);write_json(output/'replay-audit.json',replays);write_json(output/'imported-fit-costs.json',imported)
    truth_by_case={r['case_id']:np.asarray(r['UMI_source_truth']) for r in cases}
    metrics=[]
    for method in plan['methods']:
        for solver in plan['solvers']:
            selected=[r for r in rows if r['method']==method and r['solver']==solver and r['prediction_role']=='selected']
            valid=[r for r in selected if r['prediction'] is not None]
            uniform={r['case_id']:r for r in rows if r['method']==method and r['solver']==solver and r['prediction_role']=='main' and r['start']=='uniform'}
            parent_errors={m:{r['case_id']:float(np.mean((np.asarray(r['weights'])-truth_by_case[r['case_id']])**2))
                             for r in parents if r['method']==m and r['solver']==solver and 'weights' in r}
                           for m in ['normalized_shared_old','independent_flat']}
            donors_summary=[]
            for donor in cohort['donors']:
                subset=[r for r in valid if r['donor']==donor]
                differences={m:[r['RMSE']**2-parent_errors[m][r['case_id']] for r in subset if r['case_id'] in parent_errors[m]] for m in parent_errors}
                donors_summary.append({'donor':donor,'feasible_pools':len(subset),'mean_MSE':float(np.mean([r['RMSE']**2 for r in subset])) if subset else None,
                    'mean_MSE_difference_vs_parent_shared':float(np.mean(differences['normalized_shared_old'])) if differences['normalized_shared_old'] else None,
                    'mean_MSE_difference_vs_parent_free':float(np.mean(differences['independent_flat'])) if differences['independent_flat'] else None})
            errors=np.asarray([np.asarray(r['prediction'])-truth_by_case[r['case_id']] for r in valid])
            uniform_feasible=[r for r in uniform.values() if r['RMSE'] is not None]
            metrics.append({'method':method,'solver':solver,'expected_pools':len(cases),'feasible_predictions':len(valid),'converged_pools':sum(r['converged'] for r in selected),
                'RMSE_all_feasible':float(np.sqrt(np.mean([r['RMSE']**2 for r in valid]))) if valid else None,
                'single_uniform_fit_RMSE':float(np.sqrt(np.mean([r['RMSE']**2 for r in uniform_feasible]))) if uniform_feasible else None,
                'single_uniform_feasible_pools':len(uniform_feasible),
                'imported_shared_RMSE':float(np.sqrt(np.mean(list(parent_errors['normalized_shared_old'].values())))) if parent_errors['normalized_shared_old'] else None,
                'imported_free_RMSE':float(np.sqrt(np.mean(list(parent_errors['independent_flat'].values())))) if parent_errors['independent_flat'] else None,
                'per_type_RMSE':dict(zip(types,np.sqrt(np.mean(errors**2,axis=0)).tolist())) if len(valid) else {},
                'selected_initial_pools':sum(r['selected_kind']=='initial' for r in selected),'selected_starts':{name:sum(r['selected_start']==name for r in selected) for name in plan['starts']},
                'maximum_optimization_error_upper_bound_per_read':max((r['global_optimization_error_upper_bound_per_read'] for r in valid),default=None),'donors':donors_summary})
    summary={'scope':plan['scope'],'biological_units':len(cohort['donors']),'observed_pools':len(cases),'actual_fits':len(fits),'fit_roles':roles,
        'initial_points':len(initials),'prediction_rows':len(rows),'imported_parent_fits':len(imported),
        'imported_parent_fit_seconds':sum(r['seconds'] for r in imported),
        'attempt_seconds_by_role':{role:sum(r['attempt_wall_seconds'] for r in fits if r['role']==role) for role in roles},
        'metrics':metrics,'seconds':perf_counter()-started,'selection_uses_target_truth':False,'global_optimum_claim':False,'novel_method_claim':False,
        'all_uniform_replays_available':all(r['available'] for r in replays),'fit_exceptions':sum(r['status']=='fit_exception' for r in fits)}
    write_json(output/'summary.json',summary)
    if not summary['all_uniform_replays_available']:raise RuntimeError('Uniform replay unavailable; all attempts retained, no completion certification')
    return summary
