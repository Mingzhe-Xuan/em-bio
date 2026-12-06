"""Nested template/gene-context study with original free-family replay gates."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.data.program_benchmark import paired_training_counts,choose_genes,observed_pool
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.models.gene_context import context_bases
from emfm.models.template_gene_context import TemplateGeneContext,fit_template_gene_context,likelihood_seed


def run_template_gene_context(counts,metadata,baseline,plan,frozen,output):
    output=Path(output);fields=baseline['metadata_fields'];cohort=frozen['cohort']
    if any((output/name).exists() for name in ['fit-traces.jsonl','predictions.jsonl','summary.json']):raise FileExistsError('Fresh nested-study output required')
    if len(metadata)!=counts.shape[0] or any(name not in metadata for name in fields.values()):raise ValueError('Aligned original metadata required')
    if any(metadata[fields[key]].isna().any() for key in ['donor','condition']):raise ValueError('Complete donor/condition required')
    missing=metadata[fields['type']].isna().to_numpy();policy=baseline['missing_type_policy']
    if policy['mode']!='exclude_exact_count' or missing.sum()!=policy['expected_excluded_cells']:raise ValueError('Exact original labeled view required')
    counts=counts[~missing];metadata=metadata.loc[~missing].reset_index(drop=True)
    donors,conditions,labels=[metadata[fields[key]].astype(str).to_numpy() for key in ['donor','condition','type']]
    if sorted(set(donors))!=cohort['donors'] or set(conditions)!=set(cohort['condition_order']):raise ValueError('Original donor/condition units required')
    types=cohort['retained_types'];old_cases={r['case_id']:r for r in frozen['cases']}
    parent_cases={name:{r['case_id']:r for r in frozen[name+'_cases']} for name in ['sampling','regression']}
    imported=frozen['free_fits']
    if len(imported)!=plan['expected_imported_free_fits'] or len({(r['case_id'],r['solver']) for r in imported})!=len(imported):raise ValueError('Exact unique imported free fit denominator required')
    free={(r['case_id'],r['solver']):r for r in imported};settings=ProgramFitSettings(**plan['fit_settings'])
    fits=[];rows=[];cases=[];audits=[];replays=[];started=perf_counter();preparation_seconds=0.
    with (output/'fit-traces.jsonl').open('x') as trace,(output/'predictions.jsonl').open('x') as predictions:
        for donor in cohort['donors']:
            before=perf_counter()
            training,audit=paired_training_counts(counts,donors,conditions,labels,held_out=donor,condition_order=cohort['condition_order'],type_order=types)
            genes,_=choose_genes(training,**baseline['gene_selection'])
            if not np.array_equal(genes,frozen['references'][donor]['selected_gene_positions']) or len(audit['training_donors'])!=plan['expected_training_donors']:raise ValueError('Original gene axis and training donors required')
            preparation_seconds+=perf_counter()-before
            for state,condition in enumerate(cohort['condition_order']):
                before=perf_counter();case_id=donor+'|'+condition
                raw=training[:,state][:,genes,:]+baseline['reference_pseudocount'];reference=np.transpose(raw/raw.sum(axis=1,keepdims=True),(1,2,0))
                sign_seed=int.from_bytes(hashlib.sha256((str(plan['sign_seed'])+'|'+case_id).encode()).digest()[:8],'big')
                bases,basis_audit=context_bases(reference,sign_seed=sign_seed)
                if set(bases)!=set(plan['methods']):raise ValueError('Exact four frozen settings required')
                seed,seed_audit=likelihood_seed([free[(case_id,s)] for s in plan['solvers']],types=len(types),templates=reference.shape[2],floor=plan['seed_floor'])
                audits.append({'case_id':case_id,'training_donors':audit['training_donors'],'selected_gene_positions':genes,'sign_seed':sign_seed,
                    'mean_reference':reference.mean(axis=2),'bases':bases,'initial_joint_weights':seed,**seed_audit,**basis_audit})
                indices=[np.flatnonzero((donors==donor)&(conditions==condition)&(labels==label)) for label in types]
                observed,truth=observed_pool(counts,indices,genes);target=truth['UMI_source_proportions'];old=old_cases[case_id]
                if old['types']!=types or old['observed_UMIs']!=int(observed.sum()) or not np.array_equal(old['UMI_source_proportions'],target):raise ValueError('Original observed pool and UMI truth required')
                for name in parent_cases:
                    old=parent_cases[name][case_id]
                    if old['types']!=types or old['observed_UMIs']!=int(observed.sum()) or not np.array_equal(old['UMI_source_truth'],target):raise ValueError('Imported free source targets must replay')
                cases.append({'case_id':case_id,'donor':donor,'condition':condition,'types':types,'observed_UMIs':int(observed.sum()),'UMI_source_truth':target})
                preparation_seconds+=perf_counter()-before
                for method in plan['methods']:
                    for solver in plan['solvers']:
                        info={'fit_id':case_id+'|'+method+'|'+solver,'case_id':case_id,'donor':donor,'condition':condition,'method':method,'solver':solver,'mixture_family':'independent_type_templates'}
                        before=perf_counter()
                        try:
                            prepared=TemplateGeneContext(observed,reference,bases[method],prior_precision=plan['prior_precision'])
                            fit=fit_template_gene_context(prepared,solver=solver,settings=settings,initial_joint_weights=None if method=='fixed' else seed)
                            if method!='fixed':fit.update(seed_audit)
                        except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
                            fit={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
                        fit={**info,**fit,'attempt_wall_seconds':perf_counter()-before};fits.append(fit)
                        prediction=fit.get('weights');error=np.asarray(prediction)-target if prediction is not None else None;parent=free[(case_id,solver)]
                        if method=='fixed':replays.append(prediction is not None and np.max(np.abs(prediction-parent['weights']))<=plan['original_replay_weight_tolerance']
                            and np.max(np.abs(fit['joint_weights']-parent['joint_weights']))<=plan['original_replay_weight_tolerance']
                            and abs(fit['negative_log_score_per_read']-parent['negative_log_score_per_read'])<=plan['original_replay_objective_tolerance'])
                        row={**info,'prediction':prediction,'UMI_source_truth':target,'converged':fit['converged'],'status':fit['status'],
                            'RMSE':float(np.sqrt(np.mean(error**2))) if error is not None else None,
                            'negative_log_score_per_read':fit.get('negative_log_score_per_read'),'penalized_objective_per_read':fit.get('penalized_objective_per_read'),
                            'context_rank':bases[method].shape[1],'seconds':fit.get('seconds'),'target_pure_type_inputs_used_for_fit':False,'oracle':False,
                            'free_parent_RMSE':float(np.sqrt(np.mean((np.asarray(parent['weights'])-target)**2)))}
                        rows.append(row);trace.write(json.dumps(fit,default=serializable,allow_nan=False)+'\n');trace.flush()
                        predictions.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');predictions.flush()
                print(json.dumps({'case_complete':case_id,'fit_calls':len(fits)}),flush=True)
    if (len(cases),len(fits),len(rows))!=(plan['expected_pools'],plan['expected_fit_calls'],plan['expected_prediction_rows']):raise ValueError('Complete frozen pool/fit/prediction denominators required')
    write_json(output/'cases.json',cases);write_json(output/'reference-context-audit.json',audits)
    metrics=[];by_id={(r['case_id'],r['method'],r['solver']):r for r in rows}
    for method in plan['methods']:
        for solver in plan['solvers']:
            selected=[r for r in rows if r['method']==method and r['solver']==solver];valid=[r for r in selected if r['prediction'] is not None]
            errors=np.asarray([np.asarray(r['prediction'])-r['UMI_source_truth'] for r in valid]);donor_metrics=[]
            for donor in cohort['donors']:
                subset=[r for r in valid if r['donor']==donor];differences=[]
                for r in subset:
                    control=by_id[(r['case_id'],'cross_type_gene_sign_control',solver)]
                    if control['RMSE'] is not None:differences.append(r['RMSE']**2-control['RMSE']**2)
                donor_metrics.append({'donor':donor,'feasible_pools':len(subset),
                    'MSE_difference_vs_free':float(np.mean([r['RMSE']**2-r['free_parent_RMSE']**2 for r in subset])) if subset else None,
                    'MSE_difference_vs_sign_control':float(np.mean(differences)) if differences else None})
            relevant=[f for f in fits if f['method']==method and f['solver']==solver and 'weights' in f]
            metrics.append({'method':method,'solver':solver,'expected_pools':len(selected),'feasible_predictions':len(valid),'converged_pools':sum(r['converged'] for r in selected),
                'RMSE_all_feasible':float(np.sqrt(np.mean(errors**2))) if valid else None,'median_fit_seconds':float(np.median([r['seconds'] for r in valid])) if valid else None,
                'ambient_linearized_type_ambiguity_flags':sum(not f['linearized_type_invariant_over_data_nullspace'] for f in relevant),'donors':donor_metrics})
    gate=[]
    for metric in metrics:
        if metric['method'] not in plan['gate_methods']:continue
        better_free=sum(r['MSE_difference_vs_free'] is not None and r['MSE_difference_vs_free']<0 for r in metric['donors'])
        better_sign=sum(r['MSE_difference_vs_sign_control'] is not None and r['MSE_difference_vs_sign_control']<0 for r in metric['donors'])
        gate.append({'method':metric['method'],'solver':metric['solver'],'primary_method':metric['method']==plan['primary_method'],
            'donors_better_than_free':better_free,'donors_better_than_sign_control':better_sign,
            'passes_exploratory_gate':metric['feasible_predictions']==plan['expected_pools'] and metric['converged_pools']>=plan['minimum_converged_pools']
                and better_free>=plan['required_improved_donors'] and better_sign>=plan['required_improved_donors']})
    summary={'scope':plan['scope'],'biological_units':len(cohort['donors']),'actual_fits':len(fits),'prediction_rows':len(rows),'observed_pools':len(cases),
        'metrics':metrics,'exploratory_gates':gate,'fit_exceptions':sum(f['status']=='fit_exception' for f in fits),'all_free_replays_available':all(replays),
        'imported_free_fits':len(imported),'imported_free_fit_seconds':sum(r['seconds'] for r in imported),'preparation_seconds':preparation_seconds,
        'training_context_spectrum_by_case':[{'case_id':r['case_id'],**r['spectrum']} for r in audits],
        'new_attempt_seconds':sum(f['attempt_wall_seconds'] for f in fits),'seconds':perf_counter()-started,
        'target_pure_type_information_enters_fit':False,'same_cohort_hypothesis_selection':True,'novel_algorithm_claim':False,'unconditional_cell_number_identification':False}
    write_json(output/'summary.json',summary)
    if not all(replays):raise RuntimeError('Original free replay unavailable; all outputs retained but completion withheld')
    return summary
