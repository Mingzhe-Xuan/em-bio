"""Left-out cell-type prediction with paired references and alignment controls."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from emfm.data.program_benchmark import paired_training_counts,choose_genes,observed_pool
from emfm.evaluation.program_screen.evaluate import write_json,serializable
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from .core import fit_anchor_context,score_profile,target_profiles_by_alignment


def run_context_transfer(counts,metadata,baseline,plan,frozen,output):
    output=Path(output);fields=baseline['metadata_fields'];cohort=frozen['cohort']
    if len(metadata)!=counts.shape[0] or any(name not in metadata for name in fields.values()):raise ValueError('Original aligned metadata required')
    if any(metadata[fields[name]].isna().any() for name in ('donor','condition')):raise ValueError('Complete original donor/condition required')
    missing=metadata[fields['type']].isna().to_numpy();policy=baseline['missing_type_policy']
    if policy['mode']!='exclude_exact_count' or missing.sum()!=policy['expected_excluded_cells']:raise ValueError('Exact labeled view required')
    counts=counts[~missing];metadata=metadata.loc[~missing].reset_index(drop=True)
    donors,conditions,labels=[metadata[fields[key]].astype(str).to_numpy() for key in ('donor','condition','type')]
    if sorted(set(donors))!=cohort['donors'] or set(conditions)!=set(cohort['condition_order']):raise ValueError('All original donors/conditions required')
    types=cohort['retained_types'];original_cases={r['case_id']:r for r in frozen['cases']}
    settings=ProgramFitSettings(**plan['fit_settings']);fits=[];rows=[];transfers=[];queries=[]
    pairs={}
    for pair in plan['lineage_pairs']:
        if len(pair)!=2 or any(label in pairs for label in pair):raise ValueError('Distinct prespecified lineage pairs required')
        pairs[pair[0]]=pair[1];pairs[pair[1]]=pair[0]
    started=perf_counter()
    with (output/'fit-traces.jsonl').open('x') as fit_stream,(output/'predictions.jsonl').open('x') as prediction_stream:
        def save_row(row):
            rows.append(row);prediction_stream.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');prediction_stream.flush()
        def fit_one(reference,observed,solver,fit_id,role,anchor_labels):
            try:fit=fit_anchor_context(reference,observed,solver=solver,settings=settings)
            except (ValueError,FloatingPointError,RuntimeError) as error:fit={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
            record={'fit_id':fit_id,'role':role,'anchor_labels':anchor_labels,**fit}
            fits.append(record);fit_stream.write(json.dumps(record,default=serializable,allow_nan=False)+'\n');fit_stream.flush()
            return fit
        for donor in cohort['donors']:
            training,training_audit=paired_training_counts(counts,donors,conditions,labels,held_out=donor,
                condition_order=cohort['condition_order'],type_order=types)
            genes,_=choose_genes(training,**baseline['gene_selection'])
            if not np.array_equal(genes,frozen['references'][donor]['selected_gene_positions']):raise ValueError('Original training-only gene positions required')
            if len(training_audit['training_donors'])!=plan['expected_training_donors']:raise ValueError('Frozen complete reference donor count required')
            for state,condition in enumerate(cohort['condition_order']):
                case_id=donor+'|'+condition
                indices=[np.flatnonzero((donors==donor)&(conditions==condition)&(labels==label)) for label in types]
                observed,truth=observed_pool(counts,indices,genes)
                old=original_cases[case_id]
                if (old['types']!=types or old['observed_UMIs']!=int(observed.sum())
                        or not np.array_equal(old['UMI_source_proportions'],truth['UMI_source_proportions'])):raise ValueError('Original observed pool and target axis must replay')
                pure=np.stack([np.asarray(counts[index][:,genes].sum(axis=0)).ravel() for index in indices],axis=1)
                raw=training[:,state][:,genes,:]+plan['reference_pseudocount_per_gene']
                normalized=raw/raw.sum(axis=1,keepdims=True)
                reference=np.transpose(normalized,(1,2,0))
                for k,label in enumerate(types):
                    query_id=case_id+'|'+label;target=pure[:,k];target_reference=reference[:,k,:]
                    uniform_score=score_profile(target,target_reference.mean(axis=1))
                    base={'query_id':query_id,'case_id':case_id,'donor':donor,'condition':condition,'target_type':label,
                          'target_UMIs':int(target.sum()),'uniform_negative_log_score_per_read':uniform_score,
                          'pure_type_anchor_inputs_not_deployable':True}
                    queries.append(base)
                    save_row({**base,'recipe':'uniform','solver':None,'alignment':'uniform','fit_id':None,
                              'negative_log_score_per_read':uniform_score,'delta_vs_uniform':0.,'converged':True,'target_type_used_for_fit':False})
                    for solver in plan['solvers']:
                        fit_id=query_id+'|target_oracle|'+solver
                        fit=fit_one(target_reference[:,None,:],target[:,None],solver,fit_id,'target_type_in_sample_oracle',[label])
                        value=score_profile(target,target_reference@fit['weights']) if 'weights' in fit else None
                        save_row({**base,'recipe':'target_oracle','solver':solver,'alignment':'self_fit','fit_id':fit_id,
                                  'negative_log_score_per_read':value,'delta_vs_uniform':value-uniform_score if value is not None else None,
                                  'converged':fit['converged'],'target_type_used_for_fit':True})
                    recipes={'all_other_types':[j for j in range(len(types)) if j!=k]}
                    if label in pairs and pairs[label] in types:recipes['same_lineage_partner']=[types.index(pairs[label])]
                    for recipe in plan['anchor_recipes']:
                        if recipe not in recipes:continue
                        anchors=recipes[recipe]
                        if not anchors or k in anchors:raise AssertionError('Target type must never enter transferable anchor fit')
                        for solver in plan['solvers']:
                            fit_id=query_id+'|'+recipe+'|'+solver
                            fit=fit_one(reference[:,anchors,:],pure[:,anchors],solver,fit_id,'other_type_context',[types[j] for j in anchors])
                            profiles=target_profiles_by_alignment(target_reference,fit['weights']) if 'weights' in fit else {}
                            scores={}
                            for alignment in ['aligned',*['shift_'+str(v) for v in range(1,plan['expected_training_donors'])]]:
                                value=score_profile(target,profiles[alignment]) if alignment in profiles else None
                                scores[alignment]=value
                                save_row({**base,'recipe':recipe,'solver':solver,'alignment':alignment,'fit_id':fit_id,
                                          'anchor_types':[types[j] for j in anchors], 'negative_log_score_per_read':value,
                                          'delta_vs_uniform':value-uniform_score if value is not None else None,
                                          'converged':fit['converged'],'target_type_used_for_fit':False})
                            shifts=[v for name,v in scores.items() if name!='aligned' and v is not None]
                            aligned=scores['aligned']
                            transfers.append({**base,'recipe':recipe,'solver':solver,'fit_id':fit_id,'converged':fit['converged'],
                                'aligned_delta_vs_uniform':aligned-uniform_score if aligned is not None else None,
                                'mean_shift_delta_vs_uniform':float(np.mean(shifts))-uniform_score if shifts else None,
                                'aligned_minus_mean_shift':aligned-float(np.mean(shifts)) if aligned is not None and shifts else None})
                print(json.dumps({'case_complete':case_id,'fit_calls':len(fits),'prediction_rows':len(rows)}),flush=True)
    if (len(queries),len(transfers)//len(plan['solvers']),len(fits),len(rows))!=(plan['expected_target_type_cases'],plan['expected_anchor_cases'],plan['expected_fit_calls'],plan['expected_prediction_rows']):raise ValueError('Every frozen query/anchor/fit/prediction denominator required')
    counts_by_role={'uniform':sum(r['recipe']=='uniform' for r in rows),'oracle':sum(r['recipe']=='target_oracle' for r in rows),'transfer':sum(r['recipe'] in plan['anchor_recipes'] for r in rows)}
    if any(counts_by_role[name]!=plan['expected_'+name+'_rows'] for name in counts_by_role):raise ValueError('Explicit baseline/oracle/transfer row denominators required')
    write_json(output/'queries.json',queries);write_json(output/'transfer-cases.json',transfers)
    metrics=[]
    for recipe in plan['anchor_recipes']:
        for solver in plan['solvers']:
            selected=[r for r in transfers if r['recipe']==recipe and r['solver']==solver]
            feasible=[r for r in selected if r['aligned_delta_vs_uniform'] is not None]
            per_donor=[]
            for donor in cohort['donors']:
                subset=[r for r in feasible if r['donor']==donor]
                per_donor.append({'donor':donor,'feasible_queries':len(subset),
                    'mean_aligned_delta_vs_uniform':float(np.mean([r['aligned_delta_vs_uniform'] for r in subset])) if subset else None,
                    'mean_aligned_minus_mean_shift':float(np.mean([r['aligned_minus_mean_shift'] for r in subset])) if subset else None})
            metrics.append({'recipe':recipe,'solver':solver,'expected_queries':len(selected),'feasible_queries':len(feasible),
                'converged_queries':sum(r['converged'] for r in selected),
                'mean_aligned_delta_vs_uniform':float(np.mean([r['aligned_delta_vs_uniform'] for r in feasible])) if feasible else None,
                'mean_aligned_minus_mean_shift':float(np.mean([r['aligned_minus_mean_shift'] for r in feasible])) if feasible else None,
                'aligned_better_than_uniform_queries':sum(r['aligned_delta_vs_uniform']<0 for r in feasible),'donors':per_donor})
    summary={'scope':plan['scope'],'biological_units':len(cohort['donors']),'target_type_queries':len(queries),
             'anchor_cases':len(transfers)//len(plan['solvers']),'actual_fits':len(fits),'prediction_rows':len(rows),
             'row_roles':counts_by_role,'metrics':metrics,'seconds':perf_counter()-started,
             'no_deployable_cell_fraction_result':True,'negative_delta_means_better_prediction':True,
             'reference_matching_is_not_a_novelty_claim':True}
    write_json(output/'summary.json',summary)
    return summary
