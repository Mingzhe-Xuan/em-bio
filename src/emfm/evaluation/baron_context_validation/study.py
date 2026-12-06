"""Frozen unpaired independent validation, not a retuning cohort."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.data.baron_pancreas.benchmark import training_reference
from emfm.data.program_benchmark import observed_pool
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.evaluation.template_context_validation.study import own_sign_control
from emfm.evaluation.template_context_validation.summary import summarize
from emfm.models.gene_context import context_bases
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.models.template_gene_context import TemplateGeneContext,fit_template_gene_context
from emfm.models.template_gene_context.ecme import fit_strict_free,fit_template_ecme


def run_baron_context_validation(counts,metadata,plan,source_audit,output):
    output=Path(output);started=perf_counter();settings=ProgramFitSettings(**plan['fit_settings'])
    if any((output/name).exists() for name in ['fit-traces.jsonl','predictions.jsonl','summary.json']):raise FileExistsError('Fresh independent validation output required')
    fields=['donor','cell_type','condition','cell_id']
    if len(metadata)!=counts.shape[0] or any(k not in metadata or metadata[k].isna().any() for k in fields) or metadata['cell_id'].duplicated().any():raise ValueError('Original aligned complete author metadata required')
    donors,labels=metadata['donor'].astype(str).to_numpy(),metadata['cell_type'].astype(str).to_numpy();types=plan['types']
    if sorted(set(donors))!=plan['donors'] or set(metadata['condition'])!={'unpaired_baseline'}:raise ValueError('Four original unpaired human donors required')
    if not source_audit['ready_for_conditional_RNA_source_benchmark'] or source_audit['paired_conditions'] or source_audit['eligible_common_types']!=types or source_audit['minimum_source_cells']!=plan['minimum_source_cells']:raise ValueError('Frozen independent source audit and common-type support required')
    if any(np.sum((donors==d)&(labels==label))<plan['minimum_source_cells'] for d in plan['donors'] for label in types):raise ValueError('Frozen every-donor/type minimum support required')
    fits=[];rows=[];cases=[];audits=[];seeds=[];preparation_seconds=0.
    with (output/'fit-traces.jsonl').open('x') as trace,(output/'predictions.jsonl').open('x') as predictions:
        for donor in plan['donors']:
            before=perf_counter();reference,genes,audit=training_reference(counts,donors,labels,held_out=donor,types=types,**plan['gene_selection'],pseudocount=plan['reference_pseudocount'])
            if len(audit['training_donors'])!=plan['expected_training_donors']:raise ValueError('Three training donors required')
            case_id=donor+'|unpaired_baseline';sign_seed=int.from_bytes(hashlib.sha256((str(plan['sign_seed'])+'|'+case_id).encode()).digest()[:8],'big')
            bases,basis_audit=context_bases(reference,sign_seed=sign_seed);basis=bases['mean_log_covariance'];sign=own_sign_control(basis,seed=sign_seed)
            observed,truth=observed_pool(counts,[np.flatnonzero((donors==donor)&(labels==label)) for label in types],genes);target=truth['UMI_source_proportions']
            cases.append({'case_id':case_id,'donor':donor,'condition':'unpaired_baseline','types':types,'observed_UMIs':int(observed.sum()),'UMI_source_truth':target,
                'source_cells':truth['source_cells'],'cell_count_truth_recorded_but_not_fit_target':truth['cell_count_proportions']})
            audits.append({'case_id':case_id,**audit,**basis_audit,'reference':reference,'mean_basis':basis,'own_sign_basis':sign,'sign_seed':sign_seed,
                'own_sign_preserves_raw_row_variances_and_Gram':True,'post_template_normalization_variance_equivalence_not_claimed':True})
            preparation_seconds+=perf_counter()-before;family_seeds={}
            for method,spec in plan['methods'].items():
                family=spec['family'];info={'fit_id':case_id+'|'+method,'case_id':case_id,'donor':donor,'condition':'unpaired_baseline','method':method,'family':family}
                ref=reference if family=='templates' else reference.mean(axis=2,keepdims=True)
                chosen={'fixed':np.empty((len(genes),0)),'mean':basis,'sign':sign,'cross':bases['cross_type_covariance']}[spec['basis']];before=perf_counter()
                try:
                    prepared=TemplateGeneContext(observed,ref,chosen,prior_precision=plan['prior_precision'])
                    if spec['basis']=='fixed':fit=fit_strict_free(prepared,settings=settings)
                    elif family not in family_seeds:raise RuntimeError('New own-family strict seed unavailable; no target-derived substitute')
                    elif spec['solver']=='ecme':fit=fit_template_ecme(prepared,settings=settings,initial_joint_weights=family_seeds[family])
                    else:fit=fit_template_gene_context(prepared,solver=spec['solver'],settings=settings,initial_joint_weights=family_seeds[family])
                except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
                    fit={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
                fit={**info,**fit,'attempt_wall_seconds':perf_counter()-before};fits.append(fit)
                if spec['basis']=='fixed' and 'joint_weights' in fit:
                    seed=np.maximum(np.asarray(fit['joint_weights']).reshape(-1),plan['seed_floor']);seed/=seed.sum();family_seeds[family]=seed
                    seeds.append({'case_id':case_id,'family':family,'source_fit_id':fit['fit_id'],'source_converged':fit['converged'],'initial_joint_weights':seed,'selection_uses_target_truth':False})
                prediction=fit.get('weights');error=np.asarray(prediction)-target if prediction is not None else None
                row={**info,'prediction':prediction,'UMI_source_truth':target,'converged':fit['converged'],'status':fit['status'],
                    'RMSE':float(np.sqrt(np.mean(error**2))) if error is not None else None,'negative_log_score_per_read':fit.get('negative_log_score_per_read'),
                    'penalized_objective_per_read':fit.get('penalized_objective_per_read'),'seconds':fit.get('seconds'),'target_pure_type_inputs_used_for_fit':False,'oracle':False}
                rows.append(row);trace.write(json.dumps(fit,default=serializable,allow_nan=False)+'\n');trace.flush();predictions.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');predictions.flush()
            print(json.dumps({'case_complete':case_id,'fit_calls':len(fits)}),flush=True)
    if (len(cases),len(fits),len(rows))!=(plan['expected_pools'],plan['expected_fit_calls'],plan['expected_prediction_rows']):raise ValueError('Complete frozen independent denominators required')
    write_json(output/'cases.json',cases);write_json(output/'reference-context-audit.json',audits);write_json(output/'strict-family-seeds.json',seeds)
    metrics=summarize(rows,fits,cases,plan,plan['donors'],types)
    mean_certificates=all(f['converged'] for f in fits if f['method']=='mean_reference_fixed')
    for gate in metrics['exploratory_gates']:
        gate['all_strict_mean_certificates']=mean_certificates;gate['passes_independent_gate']=bool(gate['passes_exploratory_gate'] and mean_certificates)
        del gate['passes_exploratory_gate']
    summary={'scope':plan['scope'],'biological_units':len(plan['donors']),'actual_fits':len(fits),'prediction_rows':len(rows),'observed_pools':len(cases),
        'new_paid_family_seeds':len(seeds),'preparation_seconds':preparation_seconds,'new_attempt_seconds':sum(f['attempt_wall_seconds'] for f in fits),'seconds':perf_counter()-started,
        'target_pure_type_information_enters_fit':False,'same_cohort_hypothesis_selection':False,'first_independent_validation':True,'novel_algorithm_claim':False,
        'unconditional_cell_number_identification':False,**metrics}
    write_json(output/'summary.json',summary)
    if len(seeds)!=plan['expected_pools']*2:raise RuntimeError('Strict family seeds unavailable; all outputs retained but completion withheld')
    return summary
