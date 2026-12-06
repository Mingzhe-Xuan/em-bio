"""Split-cell capacity bounds and paired-gene-bias eligibility, all oracle-only."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.data.program_benchmark import paired_training_counts,choose_genes,observed_pool
from emfm.evaluation.program_screen.evaluate import write_json,serializable
from emfm.evaluation.context_transfer import fit_anchor_context,score_profile
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from .core import split_cells,fit_pair_gene_bias,single_state_log_bias,biased_profile


def run_reference_capacity(counts,metadata,baseline,plan,frozen,output):
    output=Path(output);fields=baseline['metadata_fields'];cohort=frozen['cohort']
    if any((output/name).exists() for name in ['fit-traces.jsonl','predictions.jsonl','summary.json']):raise FileExistsError('Fresh oracle-diagnostic output required')
    if len(metadata)!=counts.shape[0] or any(name not in metadata for name in fields.values()):raise ValueError('Original aligned metadata required')
    if any(metadata[fields[key]].isna().any() for key in ['donor','condition']):raise ValueError('Complete donor/condition required')
    missing=metadata[fields['type']].isna().to_numpy();policy=baseline['missing_type_policy']
    if policy['mode']!='exclude_exact_count' or missing.sum()!=policy['expected_excluded_cells']:raise ValueError('Exact original labeled view required')
    counts=counts[~missing];metadata=metadata.loc[~missing].reset_index(drop=True)
    donors,conditions,labels=[metadata[fields[key]].astype(str).to_numpy() for key in ['donor','condition','type']]
    if sorted(set(donors))!=cohort['donors'] or set(conditions)!=set(cohort['condition_order']):raise ValueError('All original biological units required')
    types=cohort['retained_types'];old_cases={r['case_id']:r for r in frozen['cases']};initial_cases={r['case_id']:r for r in frozen['initialization_cases']}
    settings=ProgramFitSettings(**plan['fit_settings']);fits=[];rows=[];certificates=[];splits=[];started=perf_counter()
    with (output/'fit-traces.jsonl').open('x') as fit_stream,(output/'predictions.jsonl').open('x') as prediction_stream:
        def attempt(info,callback):
            before=perf_counter()
            try:answer=callback()
            except (ValueError,FloatingPointError,RuntimeError) as error:answer={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
            record={**info,**answer,'attempt_wall_seconds':perf_counter()-before};fits.append(record)
            fit_stream.write(json.dumps(record,default=serializable,allow_nan=False)+'\n');fit_stream.flush()
            return record
        def save(info,observed,profile,*,converged):
            value=score_profile(observed,profile) if profile is not None else None
            record={**info,'negative_log_score_per_read':value,'converged':converged,'oracle_diagnostic_only':True,'deployable_deconvolution_result':False}
            if 'baseline_per_cell_score' in info:record['delta_vs_per_cell_baseline']=value-info['baseline_per_cell_score'] if value is not None else None
            rows.append(record);prediction_stream.write(json.dumps(record,default=serializable,allow_nan=False)+'\n');prediction_stream.flush()
            return value
        for donor in cohort['donors']:
            training,audit=paired_training_counts(counts,donors,conditions,labels,held_out=donor,condition_order=cohort['condition_order'],type_order=types)
            genes,_=choose_genes(training,**baseline['gene_selection'])
            if not np.array_equal(genes,frozen['references'][donor]['selected_gene_positions']) or len(audit['training_donors'])!=plan['expected_training_donors']:raise ValueError('Original gene axis and training donors required')
            raw=training[:,:,genes,:]+baseline['reference_pseudocount'];normalized=raw/raw.sum(axis=2,keepdims=True)
            references=np.transpose(normalized,(1,2,3,0))
            per_cell=raw/np.asarray(audit['source_cells'])[:,:,None,:]
            scale=np.exp(np.log(per_cell.sum(axis=2)).mean(axis=2))
            mu=(per_cell/scale[:,:,None,None]).mean(axis=0)
            indices=[];pure=[];cell_numbers=[]
            for condition in cohort['condition_order']:
                selected=[np.flatnonzero((donors==donor)&(conditions==condition)&(labels==label)) for label in types]
                observed,truth=observed_pool(counts,selected,genes);case_id=donor+'|'+condition
                for old,key in [(old_cases[case_id],'UMI_source_proportions'),(initial_cases[case_id],'UMI_source_truth')]:
                    if old['types']!=types or old['observed_UMIs']!=int(observed.sum()) or not np.array_equal(old[key],truth['UMI_source_proportions']):raise ValueError('Original observed pool and target must replay')
                indices.append(selected);pure.append(np.stack([np.asarray(counts[x][:,genes].sum(axis=0)).ravel() for x in selected],axis=1));cell_numbers.append([len(x) for x in selected])
            pure=np.asarray(pure);cell_numbers=np.asarray(cell_numbers)
            for state,condition in enumerate(cohort['condition_order']):
                for k,label in enumerate(types):
                    query_id=donor+'|'+condition+'|'+label
                    halves=split_cells(indices[state][k],seed=plan['split_seed'],key=query_id)
                    split_counts=[np.asarray(counts[index][:,genes].sum(axis=0)).ravel() for index in halves]
                    splits.append({'query_id':query_id,'half_cells':[len(x) for x in halves],'original_source_cells':int(cell_numbers[state,k]),'type':label,'donor':donor})
                    reference=references[state,:,k,:]
                    for direction in [0,1]:
                        train,test=split_counts[direction],split_counts[1-direction]
                        within=(train+plan['within_prior_per_gene'])/(train.sum()+plan['within_prior_per_gene']*len(train))
                        info={'query_id':query_id,'donor':donor,'condition':condition,'target_type':label,'split_direction':direction,'stage':'capacity',
                              'test_UMIs':int(test.sum()),'target_type_labels_used':True,'other_half_independent':True}
                        within_score=save({**info,'recipe':'within_donor_half','test_half_used_for_fit':False},test,within,converged=True)
                        uniform_score=save({**info,'recipe':'other_donor_uniform','test_half_used_for_fit':False},test,reference.mean(axis=1),converged=True)
                        oracle=None
                        for role,data in [('convex_train_half',train),('convex_test_half_oracle',test)]:
                            fit=attempt({'fit_id':query_id+'|'+str(direction)+'|'+role,'role':role,**info},
                                lambda data=data:fit_anchor_context(reference[:,None,:],data[:,None],solver='direct',settings=settings))
                            profile=reference@fit['weights'] if 'weights' in fit else None
                            save({**info,'recipe':role,'test_half_used_for_fit':role=='convex_test_half_oracle','fit_id':fit['fit_id']},test,profile,converged=fit['converged'])
                            if role=='convex_test_half_oracle':oracle=fit
                        lower=oracle['negative_log_score_per_read']-oracle['composition_frank_wolfe_gap'] if 'weights' in oracle else None
                        if lower is not None and lower>uniform_score+plan['certificate_tolerance']:raise AssertionError('Convex supporting bound exceeded feasible uniform prediction')
                        certificates.append({**info,'convex_test_score_lower_bound':lower,'within_donor_score':within_score,
                            'lower_bound_minus_within_score':lower-within_score if lower is not None else None,
                            'empirical_convex_family_worse_than_independent_half':lower>within_score+plan['certificate_tolerance'] if lower is not None else None,
                            'not_a_population_or_fraction_identification_proof':True})
            for k,label in enumerate(types):
                anchors=[j for j in range(len(types)) if j!=k]
                anchor_counts=pure[:,:,anchors].sum(axis=2)
                anchor_expected=np.einsum('sgk,sk->sg',mu[:,:,anchors],cell_numbers[:,anchors])
                pair_id=donor+'|paired|'+label
                info={'query_id':pair_id,'donor':donor,'target_type':label,'stage':'paired_bias','anchor_types':[types[j] for j in anchors],
                      'known_anchor_cell_numbers_are_oracle':True,'target_type_excluded_from_both_anchor_states':True}
                paired=attempt({'fit_id':pair_id+'|paired_exposure','role':'paired_anchor_exposure',**info},
                    lambda:fit_pair_gene_bias(anchor_counts,anchor_expected,pseudocount=plan['bias_pseudocount'],shrinkage=plan['bias_shrinkage']))
                one=[]
                for state in [0,1]:
                    one.append(attempt({'fit_id':pair_id+'|single_bias|'+str(state),'role':'single_state_anchor_bias','source_condition':cohort['condition_order'][state],**info},
                        lambda state=state:{'log_bias':single_state_log_bias(anchor_counts[state],anchor_expected[state],pseudocount=plan['bias_pseudocount'],shrinkage=plan['bias_shrinkage']),
                                           'converged':True,'status':'closed_form_smoothed_ratio'}))
                for state,condition in enumerate(cohort['condition_order']):
                    target=pure[state,:,k];base=biased_profile(mu[state,:,k],np.zeros(len(genes)))
                    recipes={'fixed_per_cell_mean':base,'fixed_normalized_mean':references[state,:,k,:].mean(axis=1),
                        'shared_pair_gene_bias':biased_profile(mu[state,:,k],paired['log_bias']) if 'log_bias' in paired else None,
                        'same_condition_gene_bias':biased_profile(mu[state,:,k],one[state]['log_bias']) if 'log_bias' in one[state] else None,
                        'cross_condition_gene_bias':biased_profile(mu[state,:,k],one[1-state]['log_bias']) if 'log_bias' in one[1-state] else None}
                    baseline_score=score_profile(target,base)
                    for recipe,profile in recipes.items():
                        value=save({**info,'condition':condition,'recipe':recipe,'target_UMIs':int(target.sum()),'baseline_per_cell_score':baseline_score,
                            'target_type_data_used_for_bias_fit':False},target,profile,converged=profile is not None and (paired['converged'] if recipe=='shared_pair_gene_bias' else True))
            print(json.dumps({'donor_complete':donor,'fit_calls':len(fits),'prediction_rows':len(rows)}),flush=True)
    roles={role:sum(r['role']==role for r in fits) for role in plan['expected_fit_roles']}
    stages={stage:sum(r['stage']==stage for r in rows) for stage in ['capacity','paired_bias']}
    if (len(fits),len(rows),len(splits),len(certificates))!=(plan['expected_fit_calls'],plan['expected_prediction_rows'],plan['expected_type_queries'],plan['expected_capacity_certificates']) or roles!=plan['expected_fit_roles']:raise ValueError('Every frozen fit/prediction/split/certificate denominator required')
    if stages!=plan['expected_prediction_stages']:raise ValueError('Explicit capacity/bias prediction denominators required')
    write_json(output/'split-audit.json',splits);write_json(output/'capacity-certificates.json',certificates)
    bias_metrics=[]
    for recipe in plan['bias_recipes']:
        selected=[r for r in rows if r['stage']=='paired_bias' and r['recipe']==recipe];valid=[r for r in selected if r['negative_log_score_per_read'] is not None]
        donor_metrics=[]
        for donor in cohort['donors']:
            subset=[r for r in valid if r['donor']==donor]
            donor_metrics.append({'donor':donor,'feasible_queries':len(subset),'mean_delta_vs_per_cell_baseline':float(np.mean([r['delta_vs_per_cell_baseline'] for r in subset])) if subset else None})
        condition_metrics=[]
        for condition in cohort['condition_order']:
            subset=[r for r in valid if r['condition']==condition]
            condition_metrics.append({'condition':condition,'feasible_queries':len(subset),'mean_delta_vs_per_cell_baseline':float(np.mean([r['delta_vs_per_cell_baseline'] for r in subset])) if subset else None})
        bias_metrics.append({'recipe':recipe,'expected_queries':len(selected),'feasible_queries':len(valid),'converged_queries':sum(r['converged'] for r in selected),
            'mean_delta_vs_per_cell_baseline':float(np.mean([r['delta_vs_per_cell_baseline'] for r in valid])) if valid else None,'donors':donor_metrics,'conditions':condition_metrics})
    capacity_donors=[]
    for donor in cohort['donors']:
        selected=[r for r in certificates if r['donor']==donor];valid=[r for r in selected if r['convex_test_score_lower_bound'] is not None]
        capacity_donors.append({'donor':donor,'expected_directions':len(selected),'feasible_certificates':len(valid),
            'independent_half_better_than_entire_empirical_convex_family':sum(r['empirical_convex_family_worse_than_independent_half'] for r in valid),
            'mean_lower_bound_minus_within_score':float(np.mean([r['lower_bound_minus_within_score'] for r in valid])) if valid else None})
    gate=[]
    for recipe in plan['eligibility_recipes']:
        metric=next(r for r in bias_metrics if r['recipe']==recipe)
        negative=sum(r['mean_delta_vs_per_cell_baseline'] is not None and r['mean_delta_vs_per_cell_baseline']<0 for r in metric['donors'])
        passes=(metric['feasible_queries']==metric['expected_queries'] and metric['mean_delta_vs_per_cell_baseline']<0
                and negative>=plan['required_negative_donors'] and all(r['mean_delta_vs_per_cell_baseline'] is not None and r['mean_delta_vs_per_cell_baseline']<0 for r in metric['conditions']))
        gate.append({'recipe':recipe,'negative_donors':negative,'passes_frozen_exploratory_gate':passes})
    summary={'scope':plan['scope'],'biological_units':len(cohort['donors']),'actual_fits':len(fits),'fit_roles':roles,'prediction_rows':len(rows),'prediction_stages':stages,
        'type_queries':len(splits),'capacity_certificates':len(certificates),'capacity_donors':capacity_donors,'bias_metrics':bias_metrics,
        'attempt_seconds_by_role':{role:sum(r['attempt_wall_seconds'] for r in fits if r['role']==role) for role in roles},
        'fit_exceptions':sum(r['status']=='fit_exception' for r in fits),'seconds':perf_counter()-started,'paired_bias_eligibility':gate,
        'both_bias_recipes_pass_exploratory_gate':all(r['passes_frozen_exploratory_gate'] for r in gate),
        'oracle_diagnostic_only':True,'no_deployable_fraction_or_causal_claim':True,'no_population_hull_membership_claim':True}
    write_json(output/'summary.json',summary)
    return summary
