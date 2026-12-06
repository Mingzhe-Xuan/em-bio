"""Strict baseline, own-covariance control and same-MAP solver checks."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.data.program_benchmark import paired_training_counts,choose_genes,observed_pool
from emfm.evaluation.program_screen.evaluate import serializable,write_json
from emfm.models.shared_program_deconvolution import ProgramFitSettings
from emfm.models.gene_context import context_bases
from emfm.models.template_gene_context import TemplateGeneContext,fit_template_gene_context
from emfm.models.template_gene_context.ecme import fit_strict_free,fit_template_ecme
from .summary import summarize


def own_sign_control(basis,*,seed):
    signs=np.random.default_rng(seed).choice([-1.,1.],size=basis.shape[0]);control=signs[:,None]*basis
    if not np.array_equal(np.sum(control**2,axis=1),np.sum(basis**2,axis=1)):raise AssertionError('Own gene variances changed')
    np.testing.assert_allclose(control.T@control,basis.T@basis,rtol=1e-13,atol=1e-13)
    return control


def run_template_context_validation(counts,metadata,baseline,plan,frozen,output):
    output=Path(output);fields=baseline['metadata_fields'];cohort=frozen['cohort'];started=perf_counter()
    if any((output/name).exists() for name in ['fit-traces.jsonl','predictions.jsonl','summary.json']):raise FileExistsError('Fresh validation output required')
    if len(metadata)!=counts.shape[0] or any(name not in metadata for name in fields.values()):raise ValueError('Aligned original metadata required')
    if any(metadata[fields[key]].isna().any() for key in ['donor','condition']):raise ValueError('Complete donor/condition required')
    missing=metadata[fields['type']].isna().to_numpy();policy=baseline['missing_type_policy']
    if policy['mode']!='exclude_exact_count' or missing.sum()!=policy['expected_excluded_cells']:raise ValueError('Exact original labeled view required')
    counts=counts[~missing];metadata=metadata.loc[~missing].reset_index(drop=True)
    donors,conditions,labels=[metadata[fields[key]].astype(str).to_numpy() for key in ['donor','condition','type']]
    if sorted(set(donors))!=cohort['donors'] or set(conditions)!=set(cohort['condition_order']):raise ValueError('Original donor/condition units required')
    types=cohort['retained_types'];old_cases={r['case_id']:r for r in frozen['cases']};parent_cases={r['case_id']:r for r in frozen['template_cases']}
    fits=[];rows=[];cases=[];audits=[];replays=[];preparation_seconds=0.;seeds=[]
    settings=ProgramFitSettings(**plan['fit_settings'])
    with (output/'fit-traces.jsonl').open('x') as trace,(output/'predictions.jsonl').open('x') as predictions:
        for donor in cohort['donors']:
            before=perf_counter();training,audit=paired_training_counts(counts,donors,conditions,labels,held_out=donor,condition_order=cohort['condition_order'],type_order=types)
            genes,_=choose_genes(training,**baseline['gene_selection'])
            if not np.array_equal(genes,frozen['references'][donor]['selected_gene_positions']) or len(audit['training_donors'])!=plan['expected_training_donors']:raise ValueError('Original gene axis and training donors required')
            preparation_seconds+=perf_counter()-before
            for state,condition in enumerate(cohort['condition_order']):
                before=perf_counter();case_id=donor+'|'+condition
                raw=training[:,state][:,genes,:]+baseline['reference_pseudocount'];reference=np.transpose(raw/raw.sum(axis=1,keepdims=True),(1,2,0))
                sign_seed=int.from_bytes(hashlib.sha256((str(plan['sign_seed'])+'|'+case_id).encode()).digest()[:8],'big')
                bases,basis_audit=context_bases(reference,sign_seed=sign_seed);basis=bases['mean_log_covariance'];sign=own_sign_control(basis,seed=sign_seed)
                observed,truth=observed_pool(counts,[np.flatnonzero((donors==donor)&(conditions==condition)&(labels==label)) for label in types],genes);target=truth['UMI_source_proportions']
                old,parent=old_cases[case_id],parent_cases[case_id]
                if old['types']!=types or old['observed_UMIs']!=int(observed.sum()) or not np.array_equal(old['UMI_source_proportions'],target):raise ValueError('Original observed pool and UMI truth required')
                if parent['types']!=types or parent['observed_UMIs']!=int(observed.sum()) or not np.array_equal(parent['UMI_source_truth'],target):raise ValueError('Nested parent targets must replay')
                old_audit=frozen['template_audits'][case_id]
                if not np.array_equal(old_audit['selected_gene_positions'],genes) or not np.allclose(old_audit['mean_reference'],reference.mean(axis=2),rtol=0,atol=1e-14):raise ValueError('Nested reference must replay')
                # Bases have arbitrary eigenvector signs. Their induced covariance is the invariant.
                old_basis=np.asarray(old_audit['bases']['mean_log_covariance'])
                replays.append(np.allclose(basis@basis.T,old_basis@old_basis.T,rtol=1e-10,atol=1e-12))
                zero=TemplateGeneContext(observed,reference,np.empty((len(genes),0)),prior_precision=plan['prior_precision'])
                parent_fits=[r for r in frozen['template_fixed_fits'] if r['case_id']==case_id]
                if len(parent_fits)!=2:raise ValueError('Both original fixed-template solver records required')
                for old_fit in parent_fits:
                    old_joint=np.asarray(old_fit['joint_weights']).reshape(-1)
                    replay=zero.evaluate(old_joint,np.empty(0))
                    if abs(replay['negative_log_score_per_read']-old_fit['negative_log_score_per_read'])>1e-10 or not np.allclose(zero.type_fractions(old_joint),old_fit['weights'],rtol=0,atol=1e-10):raise ValueError('Original free source likelihood and type marginals must replay')
                cases.append({'case_id':case_id,'donor':donor,'condition':condition,'types':types,'observed_UMIs':int(observed.sum()),'UMI_source_truth':target})
                audits.append({'case_id':case_id,'selected_gene_positions':genes,'training_donors':audit['training_donors'],'mean_reference':reference.mean(axis=2),
                    'mean_basis':basis,'own_sign_basis':sign,'sign_seed':sign_seed,'own_sign_preserves_raw_row_variances_and_Gram':True,
                    'post_template_normalization_variance_equivalence_not_claimed':True,**basis_audit})
                preparation_seconds+=perf_counter()-before
                seed=None;strict=None
                for method in plan['methods']:
                    info={'fit_id':case_id+'|'+method,'case_id':case_id,'donor':donor,'condition':condition,'method':method};before=perf_counter()
                    chosen=np.empty((len(genes),0)) if method=='strict_free' else sign if method.startswith('mean_sign') else basis
                    try:
                        prepared=TemplateGeneContext(observed,reference,chosen,prior_precision=plan['prior_precision'])
                        if method=='strict_free':fit=fit_strict_free(prepared,settings=settings)
                        elif seed is None:raise RuntimeError('Strict free fit unavailable; no alternate or truth-derived seed allowed')
                        elif method.endswith('ecme'):fit=fit_template_ecme(prepared,settings=settings,initial_joint_weights=seed)
                        else:fit=fit_template_gene_context(prepared,solver='em' if method.endswith('gem') else 'direct',settings=settings,initial_joint_weights=seed)
                    except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as error:
                        fit={'converged':False,'status':'fit_exception','error':type(error).__name__+': '+str(error)}
                    fit={**info,**fit,'attempt_wall_seconds':perf_counter()-before};fits.append(fit)
                    if method=='strict_free':
                        strict=fit
                        if 'joint_weights' in fit:
                            fit['old_parent_best_NLL_per_read']=min(r['negative_log_score_per_read'] for r in parent_fits)
                            fit['NLL_change_vs_old_best_free']=fit['negative_log_score_per_read']-fit['old_parent_best_NLL_per_read']
                            fit['convex_lower_bound_below_each_old_feasible_fit']=all(fit['free_family_objective_lower_bound_per_read']<=r['negative_log_score_per_read']+1e-10 for r in parent_fits)
                            if not fit['convex_lower_bound_below_each_old_feasible_fit']:raise FloatingPointError('Strict free convex lower bound violated by parent feasible point')
                            seed=np.maximum(np.asarray(fit['joint_weights']).reshape(-1),plan['seed_floor']);seed/=seed.sum();seeds.append({'case_id':case_id,'initial_joint_weights':seed,'source_fit_id':fit['fit_id'],'source_converged':fit['converged'],'selection_uses_target_truth':False})
                    prediction=fit.get('weights');error=np.asarray(prediction)-target if prediction is not None else None
                    row={**info,'prediction':prediction,'UMI_source_truth':target,'converged':fit['converged'],'status':fit['status'],
                        'RMSE':float(np.sqrt(np.mean(error**2))) if error is not None else None,'penalized_objective_per_read':fit.get('penalized_objective_per_read'),
                        'negative_log_score_per_read':fit.get('negative_log_score_per_read'),'seconds':fit.get('seconds'),'target_pure_type_inputs_used_for_fit':False,'oracle':False}
                    rows.append(row);trace.write(json.dumps(fit,default=serializable,allow_nan=False)+'\n');trace.flush();predictions.write(json.dumps(row,default=serializable,allow_nan=False)+'\n');predictions.flush()
                print(json.dumps({'case_complete':case_id,'fit_calls':len(fits),'strict_free_certified':strict['converged']}),flush=True)
    if (len(cases),len(fits),len(rows))!=(plan['expected_pools'],plan['expected_fit_calls'],plan['expected_prediction_rows']):raise ValueError('Complete frozen denominators required')
    write_json(output/'cases.json',cases);write_json(output/'reference-context-audit.json',audits);write_json(output/'strict-free-seeds.json',seeds)
    summary={'scope':plan['scope'],'biological_units':len(cohort['donors']),'actual_fits':len(fits),'prediction_rows':len(rows),'observed_pools':len(cases),
        'strict_free_seeds':len(seeds),'all_parent_reference_replays':bool(all(replays)),'preparation_seconds':preparation_seconds,
        'new_attempt_seconds':sum(f['attempt_wall_seconds'] for f in fits),'seconds':perf_counter()-started,
        'target_pure_type_information_enters_fit':False,'same_cohort_hypothesis_selection':True,'novel_algorithm_claim':False,'unconditional_cell_number_identification':False,
        **summarize(rows,fits,cases,plan,cohort['donors'],types)}
    write_json(output/'summary.json',summary)
    if not all(replays) or len(seeds)!=plan['expected_pools']:raise RuntimeError('Parent replay or strict free seeds unavailable; outputs retained but completion withheld')
    return summary
