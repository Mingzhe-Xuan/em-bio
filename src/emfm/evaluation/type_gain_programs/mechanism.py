"""A source-only falsification test on the original frozen gene partitions."""
from time import perf_counter
import numpy as np
from emfm.models.type_gain_programs import ProgramMassSource,fit_common,fit_type_gain,predict_source,gain_permutation


METHODS=['pooled','common_gain','type_gain','permuted_type_gain','saturated']


def _attempt(function,**kwargs):
    try:return function(**kwargs)
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        return {'converged':False,'status':'source_fit_exception','error':type(exc).__name__+': '+str(exc)}


def program_counts(counts_by_type,labels):
    g=np.asarray(labels)
    if (g.ndim!=1 or not np.issubdtype(g.dtype,np.integer)
            or not np.array_equal(np.unique(g),np.arange(len(np.unique(g))))):raise ValueError('Original complete contiguous frozen gene programs required')
    result=[]
    for x in counts_by_type:
        x=np.asarray(x,float)
        if x.ndim!=2 or len(x)!=len(g):raise ValueError('Exact original gene axis required')
        y=np.zeros((len(np.unique(g)),x.shape[1]));np.add.at(y,g,x);result.append(y)
    return result


def fit_source(source,names,labels,plan,semantics,seed,*,fractional=False):
    before=perf_counter();model=ProgramMassSource(program_counts(source,labels),names,alignment_semantics=semantics,
                        prior_strength=plan['type_gain_prior_strength'],allow_fractional_counts=fractional)
    pooled=model.adjusted.sum(axis=2);pooled/=pooled.sum(axis=1,keepdims=True)
    fits={'pooled':{'converged':True,'probability':np.repeat(pooled[:,:,None],model.contexts,axis=2)},
          'saturated':{'converged':True,'probability':model.adjusted/(model.adjusted_depth[:,None,:]+(~model.mask)[:,None,:])}}
    # Predictions at missing pairs are not scored; keep them proper as well.
    fits['saturated']['probability']=np.where(model.mask[:,None,:],fits['saturated']['probability'],pooled[:,:,None])
    if model.availability['trusted_shared_condition']:
        fits['common_gain']=_attempt(fit_common,model=model,max_iterations=plan['type_gain_fit']['max_inner_iterations'],
                                       gradient_tolerance=plan['type_gain_fit']['gradient_tolerance'])
    else:fits['common_gain']={'converged':False,'status':'unverified_cross_type_context_alignment'}
    fits['type_gain']=_attempt(fit_type_gain,model=model,seed=seed,**plan['type_gain_fit'])
    if fits['type_gain']['converged']:
        permuted,audit=gain_permutation(fits['type_gain']['gains'],seed=seed+1)
        if audit['not_scale_sign_equivalent_for_at_least_one_program']:
            fits['permuted_type_gain']=_attempt(fit_common,model=model,gains=permuted,
                max_iterations=plan['type_gain_fit']['max_inner_iterations'],gradient_tolerance=plan['type_gain_fit']['gradient_tolerance'])
        else:fits['permuted_type_gain']={'converged':False,'status':'permutation_does_not_change_model_family'}
        fits['permuted_type_gain']['permutation_audit']=audit
    else:fits['permuted_type_gain']={'converged':False,'status':'trained_gain_ineligible'}
    return model,{'fits':fits,'source_availability':model.availability,'background_program':model.background,
        'background_selection':'largest actual training RNA program; reference choice is a model assumption',
        'physical_RNA_exposures':model.exposures,'actual_program_counts':model.raw,'observed_type_context_mask':model.mask,
        'source_context_names':model.names,'source_counts_are_integer':model.integer_input,
        'seconds':perf_counter()-before,'source_only':True,'original_frozen_gene_partition':True,
        'source_gain_model_is_original_algorithm_claim':False}


def evaluate_source_unit(source,names,labels,halves,frozen_validation,plan,*,semantics,seed,fractional=False):
    model,full=fit_source(source,names,labels,plan,semantics,seed,fractional=fractional);directions=[]
    if bool(halves is not None)!=bool(frozen_validation['directions']):raise ValueError('Exact original independent source availability required')
    for record in frozen_validation['directions']:
        direction=record['direction'];a,b=direction.split('->');fit=record.get('training_count_fit',{})
        if not fit.get('converged') or 'count' not in record.get('training_partitions',{}):
            directions.append({'direction':direction,'original_source_partition_qualified':False,
                'scores':{m:{'eligible':False,'status':'frozen_original_partition_ineligible'} for m in METHODS}});continue
        g=np.asarray(record['training_partitions']['count'],int)
        train,answer=fit_source(halves[a],names,g,plan,semantics,seed+(0 if a=='A' else 1),fractional=fractional)
        scores={}
        for method,fitted in answer['fits'].items():
            if not fitted['converged']:
                scores[method]={'eligible':False,'status':fitted.get('status')};continue
            try:scores[method]={'eligible':True,**predict_source(train,fitted,program_counts(halves[b],g),names)}
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
                scores[method]={'eligible':False,'status':'source_prediction_exception','error':type(exc).__name__+': '+str(exc)}
        directions.append({'direction':direction,'original_source_partition_qualified':True,'training':answer,'scores':scores})
    return {'full_source':full,'directions':directions,'independent_validation_available':bool(directions),
            'new_query_fits':0,'query_counts_or_truth_used_for_training':False,'query_method_selected':False,
            'source_gain_prediction_is_deconvolution_accuracy_claim':False}


def summarize_units(records):
    groups=sorted({r['dataset'] for r in records});result=[]
    for dataset in groups:
        selected=[r['result'] for r in records if r['dataset']==dataset]
        directions=[d for r in selected for d in r['directions']];metrics=[]
        for method in METHODS:
            scores=[d['scores'][method] for d in directions];complete=bool(scores) and all(s['eligible'] for s in scores)
            metrics.append({'method':method,'directions':len(scores),'qualified_directions':sum(bool(s['eligible']) for s in scores),
                'mean_program_NLL_per_RNA':float(np.mean([s['program_NLL_per_RNA'] for s in scores])) if complete else None,
                'mean_type_equal_program_NLL':float(np.mean([s['type_equal_program_NLL'] for s in scores])) if complete else None})
        pairs=[]
        for control in ['pooled','common_gain','permuted_type_gain','saturated']:
            eligible=[d for d in directions if d['scores']['type_gain']['eligible'] and d['scores'][control]['eligible']]
            diffs=[d['scores']['type_gain']['program_NLL_per_RNA']-d['scores'][control]['program_NLL_per_RNA'] for d in eligible]
            pairs.append({'control':control,'directions':len(directions),'qualified_pairs':len(eligible),
                'type_gain_wins':sum(v<0 for v in diffs),'mean_difference_qualified_only_diagnostic':float(np.mean(diffs)) if diffs else None,
                'complete_comparison':bool(directions) and len(eligible)==len(directions)})
        result.append({'dataset':dataset,'source_units':len(selected),'units_with_validation':sum(bool(r['directions']) for r in selected),
            'full_source_gain_qualified':sum(r['full_source']['fits']['type_gain']['converged'] for r in selected),
            'full_source_gain_locally_identified':sum(bool(r['full_source']['fits']['type_gain'].get('locally_identified_source_gains')) for r in selected),
            'metrics':metrics,'paired_diagnostics':pairs})
    return {'datasets':result,'new_query_fits':0,'method_selection':False,
            'independent_new_biological_population_confirmation':False,'original_four_benchmarks_only':True}
